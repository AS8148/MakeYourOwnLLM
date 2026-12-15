"""Tests for `scripts/diagnostics/__main__.py` CLI routing, strict DAG, and `_common.py` helpers."""

from __future__ import annotations

import ast
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from scripts.diagnostics import __main__ as diag_main
from scripts.diagnostics import _common

DIAG_DIR = Path(__file__).resolve().parents[1] / "scripts" / "diagnostics"


class DiagnosticsRoutingAndCommonTests(unittest.TestCase):
    def test_strict_dag_no_circular_imports_and_no_v9_theater(self) -> None:
        graph: dict[str, set[str]] = {}
        for py_file in sorted(DIAG_DIR.glob("*.py")):
            mod = py_file.stem
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            deps: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 1:
                    if node.module:
                        deps.add(node.module.split(".")[0])
                    else:
                        for alias in node.names:
                            deps.add(alias.name)
            graph[mod] = deps

        # Detect cycles via DFS
        visiting: set[str] = set()
        visited: set[str] = set()

        def dfs(node: str) -> None:
            if node in visited:
                return
            self.assertNotIn(node, visiting, f"Circular import detected involving {node}")
            visiting.add(node)
            for nxt in graph.get(node, ()):
                if nxt in graph:
                    dfs(nxt)
            visiting.remove(node)
            visited.add(node)

        for mod in graph:
            dfs(mod)
        self.assertEqual(graph["_common"], set(), "_common.py must be a pure leaf module")

    def test_common_strict_json_checkpoint_ids_and_float64_parity(self) -> None:
        self.assertEqual(_common.decode_json('{"a": 1, "b": 2}'), {"a": 1, "b": 2})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            _common.decode_json('{"a": 1, "a": 2}')
        for bad in ("NaN", "Infinity", "-Infinity"):
            with self.assertRaisesRegex(ValueError, "invalid JSON number"):
                _common.decode_json(f'{{"x": {bad}}}')

        self.assertEqual(_common.parse_checkpoint_id("base:w6b_final_s42:5100"), ("base", "w6b_final_s42", 5100))
        self.assertTrue(_common.is_checkpoint_id("sft:tag:1280"))
        for bad_id in ("", "unknown:tag:1", "base:..:1", "base:tag:-1", "base:tag:abc"):
            self.assertFalse(_common.is_checkpoint_id(bad_id))
            with self.assertRaises(ValueError):
                _common.parse_checkpoint_id(bad_id)

        # Stage C C_data > 2^53 float64 comparison
        cdata = 15_234_422_109_509_222_400
        self.assertTrue(_common._equal_number(float(cdata), cdata))
        self.assertFalse(_common._equal_number(float(cdata) * 1.01, cdata))
        self.assertFalse(_common._equal_number(True, 1.0))

    def test_cli_help_and_output_collision_rejection(self) -> None:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            diag_main.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        for cmd in (
            "runtime", "eval-feasibility", "exposure-pt", "exposure-sft", "exposure-match",
            "replay", "telemetry", "checkpoint-curve-freeze", "checkpoint-curve",
            "partition", "official-eval", "paired-eval", "diagnose", "rl-probe",
            "loop-probe", "defaults-probe", "rl-accounting", "rl-freeze-pool", "release-audit",
        ):
            self.assertIn(cmd, out.getvalue())

        with tempfile.TemporaryDirectory() as td:
            existing = Path(td) / "exists.json"
            existing.write_text("{}", encoding="utf-8")
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc = diag_main.main(["--run-id", "test-run", "--output", str(existing), "runtime", "--probe-length", "8"])
            self.assertEqual(rc, 2)
            self.assertIn("output already exists", err_buf.getvalue())

    def test_cli_writes_valid_receipt_on_runtime_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "rt.json"
            rc = diag_main.main([
                "--run-id", "smoke-rt",
                "--output", str(out_path),
                "runtime",
                "--depth", "2", "--aspect-ratio", "16", "--head-dim", "16",
                "--max-seq-len", "16", "--vocab-size", "64", "--probe-length", "8", "--no-train",
            ])
            self.assertEqual(rc, 0)
            receipt = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(receipt["schema_version"], 1)
            self.assertEqual(receipt["tool"], "runtime")
            self.assertEqual(receipt["run_id"], "smoke-rt")
            self.assertEqual(receipt["status"], "ok")


if __name__ == "__main__":
    unittest.main()
