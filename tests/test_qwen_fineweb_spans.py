"""FineWeb span evidence is bound to originals; test fixtures never train a model."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.data_audit import qwen_fineweb_spans as spans
from scripts.data_audit import qwen_selection_worker as worker


class SpanTests(unittest.TestCase):
    def test_frozen_envelope_preserves_original_bytes_and_bpe_boundaries(self):
        original = "α body\r\nMenu ☃\u2028純"
        prompt = spans.make_prompt(original, [[1, 7], [8, 17], [18, 22]])
        self.assertEqual(prompt.partition("\n")[2],
                         '{"ranges":[[1,7,0,0],[8,17,0,1],[18,22,1,2]],"lines":["α body\\r\\n","Menu ☃\u2028","純"]}')
        recovered, ranges = spans.parse_prompt(prompt)
        self.assertEqual(recovered.encode("utf-8"), original.encode("utf-8"))
        self.assertEqual(ranges, ((1, 7), (8, 17), (18, 22)))
        score = spans.parse_evidence(prompt, {"e": [[0, 0, "B", ""], [1, 1, "C", "Menu"], [2, 2, "B", ""]]})
        self.assertEqual(score, {"evidence": [[1, 7, "B"], [8, 9, "B"], [9, 13, "C"], [20, 22, "B"]]})
        split_quote = spans.make_prompt(original, [[15, 16]])
        self.assertEqual(spans.parse_evidence(split_quote, {"e": [[1, 1, "B", "☃"]]}),
                         {"evidence": [[15, 16, "B"]]})

    def test_invalid_prompt_fields_line_boundaries_and_offsets_fail(self):
        for envelope in (
            '{"lines":["x"],"lines":["x"],"ranges":[[0,1,0,0]]}',
            '{"lines":["x"],"ranges":[[0,1,0,0]],"ranges":[[0,1,0,0]]}',
            '{"lines":["x"],"ranges":[[0,1,0,0]],"publisher":"leak"}',
            '{"lines":["x\\r","\\ny"],"ranges":[[0,1,0,0]]}',
            '{"lines":["x\\ny"],"ranges":[[0,1,0,0]]}',
            '{"lines":["\\ud800"],"ranges":[[0,1,0,0]]}',
            '{"lines":["x\\n","y"],"ranges":[[0,2,0,1]]}',
            '{"lines":["x\\n","y"],"ranges":[[2,3,0,1]]}',
            '{"lines":["x"],"ranges":[[0,1,false,0]]}',
            '{"lines":["xy"],"ranges":[[0,2,0,0],[1,2,0,0]]}',
            '{"lines":["xy"],"ranges":[[1,2,0,0],[0,1,0,0]]}',
            '{"lines":["x"],"ranges":[[1,2,0,0]]}',
        ):
            with self.subTest(envelope=envelope), self.assertRaises(ValueError):
                spans.parse_prompt(spans.RUBRIC + envelope)

    def test_conflicts_are_rejected_before_clipping(self):
        original = "alpha beta gamma\n"
        reply = {"e": [[0, 0, "C", "beta"], [0, 0, "B", ""]]}
        # Contradiction outside the paid range, crossing its edge, and inside it.
        for bounds in ([[0, 5]], [[7, 11]], [[6, 10]]):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                spans.parse_evidence(spans.make_prompt(original, bounds), reply)
        prompt = spans.make_prompt(original, [[0, 6], [6, 11], [12, 17]])
        reply = {"e": [[0, 0, "B", "gamma"], [0, 0, "B", "beta"], [0, 0, "B", ""]]}
        self.assertEqual(spans.parse_evidence(prompt, reply), {"evidence": [[0, 11, "B"], [12, 17, "B"]]})

    def test_only_single_line_unique_verbatim_quotes_and_whole_lines_are_usable(self):
        prompt = spans.make_prompt("ababa\r\n\nfield: value\n", [[0, 21]])
        for reply in (
            {"e": [[0, 0, "B", "aba"]]},  # overlapping occurrences are still ambiguous
            {"e": [[0, 2, "B", "field: value"]]},
            {"e": [[0, 2, "B", ""]]},  # includes a blank line
            {"e": [[2, 2, "B", "field: value\n"]]},
            {"e": [[2, 2, "B", "field:value"]]},
            {"e": [[2, 2, "B", " "]]},
            {"e": [[False, 0, "B", ""]]},
            {"e": [[2, 1, "B", ""]]},
            {"e": [[3, 3, "B", ""]]},
            {"e": [[2, 2, "body", ""]]},
            {"e": [] , "confidence": 1},
            {"e": [[2, 2, "B", "value"]] * 41},
        ):
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                spans.parse_evidence(prompt, reply)
        self.assertEqual(spans.parse_evidence(prompt, {"e": [[2, 2, "B", "value"]] * 40}),
                         {"evidence": [[15, 20, "B"]]})
        with self.assertRaises(ValueError):
            spans.parse_evidence(prompt, {"e": [[2, 2, "B", ""], [2, 2, "C", "value"]]})

    def test_off_range_and_explicit_abstentions_have_no_credit(self):
        prompt = spans.make_prompt("article\naccount prompt", [[0, 7]])
        for reply in ({"e": [[1, 1, "C", "account prompt"]]}, {"e": []}, {"status": "abstain"}):
            with self.subTest(reply=reply):
                self.assertIsNone(spans.parse_evidence(prompt, reply))


def _queue_args(directory, rows):
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    queue = directory / "queue.jsonl"
    queue.write_bytes(data)
    return SimpleNamespace(queue=queue, queue_sha256=sha256(data).hexdigest(), receipt=directory / "receipt.jsonl",
                           schema=worker.SCHEMA, checkpoint="Qwen/fixture", revision="a" * 40,
                           max_prompt_tokens=128, max_completion_tokens=128, wall_seconds=10,
                           request_timeout_seconds=2, concurrency_per_replica=1,
                           endpoint=[f"http://127.0.0.1:{port}" for port in range(8400, 8404)])


def _row(key, original="Context\n", ranges=None):
    return {"id": key, "type": "fineweb_span", "mode": spans.MODE,
            "prompt": spans.make_prompt(original, [[0, 7]] if ranges is None else ranges),
            "max_prompt_tokens": 16, "max_completion_tokens": 16}


class SpanWorkerTests(unittest.TestCase):
    def test_queue_rejects_unbound_mode_or_tampered_envelope_before_submission(self):
        for update in ({"mode": "blind"}, {"prompt": spans.RUBRIC + '{"lines":["x"],"ranges":[[0,1,0,1]]}'}):
            with self.subTest(update=update), TemporaryDirectory() as directory:
                row = {**_row("case"), **update}
                args = _queue_args(Path(directory), [row])
                with self.assertRaisesRegex(worker.WorkerError, "invalid queue row 1"):
                    worker.run(args)
                self.assertFalse(args.receipt.exists())

    def test_worker_receipt_replays_typed_original_evidence_without_model_text(self):
        reason = "Output of private generated reasoning"
        original = "Café navigation menu"
        invented = "Invented synthetic training response"
        rows = [_row("valid", original, [[0, 5]]), _row("invented", original, [[0, 5]]),
                _row("off-range", original, [[0, 5]]), _row("wrong-output-type", original, [[0, 5]])]
        replies = [
            {"e": [[0, 0, "B", "Café"]]}, {"e": [[0, 0, "B", invented]]},
            {"e": [[0, 0, "C", "navigation menu"]]}, {"status": "answer", "answer": "200", "unit": "cows"},
        ]
        with TemporaryDirectory() as directory:
            args = _queue_args(Path(directory), rows)
            model = f"{args.checkpoint}@{args.revision}"
            tokens = [4, 5, 6]

            def replica(endpoint, path, deadline, timeout, payload=None):
                if path == "/v1/models":
                    return {"data": [{"id": model, "root": f"/fixture/snapshots/{args.revision}"}]}
                if path == "/tokenize":
                    return {"count": len(tokens), "tokens": tokens, "max_model_len": 64}
                self.assertEqual(path, "/v1/chat/completions")
                content = json.dumps(replies[args.endpoint.index(endpoint)], ensure_ascii=False)
                return {"id": f"chatcmpl-{payload['request_id']}", "model": model, "prompt_token_ids": tokens,
                        "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7,
                                  "completion_tokens_details": {"reasoning_tokens": 2}},
                        "choices": [{"index": 0, "finish_reason": "stop", "token_ids": [8, 9, 10, 11],
                                     "message": {"role": "assistant", "reasoning": reason, "content": content}}]}

            with patch.object(worker, "_http", side_effect=replica):
                worker.run(args)
            receipt = args.receipt.read_text(encoding="utf-8")
            events = [json.loads(line) for line in receipt.splitlines()]
            outcomes = {event["id"]: (event["status"], event["reason"], event["score"])
                        for event in events if event["event"] == "complete"}
            self.assertEqual(outcomes, {
                "valid": ("scored", None, {"evidence": [[0, 5, "B"]]}),
                "invented": ("unusable", "invalid_reply", None),
                "off-range": ("abstained", None, None),
                "wrong-output-type": ("unusable", "invalid_reply", None),
            })
            for raw in (original, "Café", "navigation menu", invented, reason, "cows"):
                self.assertNotIn(raw, receipt)
            with patch.object(worker, "_http", side_effect=AssertionError("closed cases must not be submitted again")):
                worker.run(args)
            self.assertEqual(args.receipt.read_text(encoding="utf-8"), receipt)


if __name__ == "__main__":
    unittest.main()
