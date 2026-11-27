import contextlib
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.diagnostics import decision as d


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    return path


LAYOUT = {"batch_size": 256, "world_size": 1, "backend": "math", "dtype": "float32", "device": "CPU"}
REVISION = "test-revision"


class DecisionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.released = self.root / "released"
        self.released.mkdir()
        self.counts = dict(zip(d.SUBSETS, (4, 5, 6, 7)))
        for family in ("math", "code"):
            path = self.released / f"{family}_val.jsonl"
            with path.open("wb") as stream:
                for subset, n in self.counts.items():
                    if not subset.startswith(f"{family}/"):
                        continue
                    for i in reversed(range(n)):
                        item = {"id": f"{subset}/{i}-é", "family": family, "subset": subset.split("/")[1]}
                        stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ": ")).encode() + b"\r\n")
        pins = {p.name: d.sha256(p) for p in self.released.iterdir()}
        for attribute, value in (("SUBSETS", self.counts), ("RELEASED_SHA256", pins), ("DRAW_COUNT", 100)):
            replacement = patch.object(d, attribute, value)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.partitions = self.root / "partitions"
        d._partition(SimpleNamespace(released=self.released, write=self.partitions, verify=None, run_id="freeze"))
        self.manifest = self.partitions / "manifest.json"
        self.panel = d.read_object(self.manifest)["panels"]["development"]

    def test_partition_matches_exact_hashed_selection_and_preserves_row_bytes(self):
        partitions = d.read_object(self.manifest)["panels"]
        for subset, n in self.counts.items():
            full = partitions["full"]["membership"][subset]
            ranked = sorted(full, key=lambda i: (hashlib.sha256(
                f"cs433-exp-v1-audit|{subset.replace('/', '|')}|{i}".encode()).digest(), i))
            audit = set(ranked[:n // 4])
            self.assertEqual(partitions["audit"]["membership"][subset], [i for i in full if i in audit])
            self.assertEqual(partitions["development"]["membership"][subset], [i for i in full if i not in audit])
        for original in self.released.iterdir():
            raw = original.read_bytes().splitlines(keepends=True)
            parts = [(self.partitions / p / original.name).read_bytes().splitlines(keepends=True) for p in ("development", "audit")]
            self.assertCountEqual(raw, parts[0] + parts[1])
        args = SimpleNamespace(released=self.released, write=None, verify=self.partitions, run_id="verify")
        self.assertEqual(d._partition(args)["status"], "ok")
        with (self.partitions / "audit" / "code_val.jsonl").open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "panel file digest mismatch"):
            d._partition(args)

    def _row(self, subset, item_id, passed):
        family, name = subset.split("/")
        extracted = "1" if family == "math" else "def solution():\n    return 1\n"
        return {"family": family, "subset": name, "id": item_id, "correct": passed, "tokens": 16,
                "flops": 32, "over_allowance": False, "output": extracted, "extracted": extracted}

    def _base_meta(self, tag, flops=100):
        return {"step": 2, "max_seq_len": 8, "device_batch_size": 1, "batch_size": 1, "total_batch_size": 8,
                "mixture": {"fineweb": 1}, "compute_ledger": {"train_flops": flops, "stages": [
                    {"stage": "base_train", "model_tag": tag, "step": 2, "flops": flops,
                     "data": {"pretrain": {"fineweb": "a" * 64}}}]}}

    def _arm(self, tag, outcome, stage="base", metadata=None, swap_during_launch=False, full_authorization=None):
        directory = self.root / tag
        directory.mkdir()
        checkpoint = directory / "model_000002.pt"
        checkpoint.write_bytes(tag.encode())
        metadata = metadata or self._base_meta(tag)
        meta_path = write_json(directory / "meta_000002.json", metadata)
        tokenizer, token_bytes = directory / "tokenizer.pkl", directory / "token_bytes.pt"
        tokenizer.write_bytes(b"toy tokenizer pin")
        token_bytes.write_bytes(b"toy byte-map pin")
        ident = f"{stage}:{tag}:2"
        panel_name = "full" if full_authorization else "development"
        panel = d.read_object(self.manifest)["panels"][panel_name]
        suite = self.released if full_authorization else self.partitions / "development"
        rows = {(s, i): self._row(s, i, outcome(s, j)) for s, ids in panel["membership"].items() for j, i in enumerate(ids)}
        rows_file = directory / "results.jsonl"
        rows_file.write_text("".join(json.dumps(row) + "\n" for row in reversed(list(rows.values()))), encoding="utf-8")
        counts = d.official_counts(rows)
        accuracies = {s: {"n": c["n"], "accuracy": c["correct"] / c["n"]} for s, c in counts.items()}
        summary = write_json(directory / "summary.json", {"model": ident, "suite": str(suite), "config": d.OFFICIAL_CONFIG,
            "budget": {"total_flops": metadata["compute_ledger"]["train_flops"]},
            "summary": {"num_problems": len(rows), "final_score": float(d.macro(counts)),
                    "subsets": accuracies, "families": {f: sum(c["accuracy"] for s, c in accuracies.items() if s.startswith(f + "/")) / 2
                                                       for f in ("math", "code")},
                    "inference_tokens_per_problem": {"mean": 16, "max": 16, "allowance": 16384, "over_allowance": 0},
                    "inference_flops_per_problem": 32}})
        args = SimpleNamespace(execute=True, isolated_offline=True, world_size=1, model=ident, checkpoint_id=None, submission=None,
                               released=self.released, panel=panel_name, suite=suite,
                               summary=directory / "captured.json", rows=directory / "captured.jsonl",
                               stdout=directory / "captured.log", output=None, run_id=tag, device_type="cpu",
                               expect_checkpoint_sha256=d.sha256(checkpoint), freeze_sha256=None)
        if full_authorization:
            current = {"checkpoint_id": ident, "eligible": True, "checkpoint_sha256": d.sha256(checkpoint),
                       "checkpoint_metadata_sha256": d.sha256(meta_path)}
            other = dict(current, checkpoint_id="base:original:2", checkpoint_sha256="a" * 64)
            winner = current if full_authorization == "selected" else other
            frozen = {"schema_version": 1, "tool": "after-round", "status": "ok", "source_revision": REVISION,
                      "panel_sha256": self.panel["panel_sha256"], "selected_checkpoint": winner["checkpoint_id"],
                      "eligible_order": [winner["checkpoint_id"]], "trials": [winner]}
            if full_authorization == "fallback":
                frozen["compliance_fallback_checkpoint"] = ident
                frozen["eligible_order"].append(ident)
                frozen["trials"].append(current)
            args.freeze = write_json(directory / "freeze.json", frozen)
            args.freeze_sha256 = d.sha256(args.freeze)
            if full_authorization == "fallback":
                args.compliance_failure = write_json(directory / "failure.json", {
                    "tool": "release-audit", "status": "failed", "source_revision": REVISION,
                    "checkpoint_id": winner["checkpoint_id"], "checkpoint_sha256": winner["checkpoint_sha256"],
                    "metadata_sha256": winner["checkpoint_metadata_sha256"], "freeze_sha256": args.freeze_sha256,
                })
                args.compliance_failure_sha256 = d.sha256(args.compliance_failure)

        def evaluator(command, stdout, stderr, check, cwd):
            self.assertIn("scripts.evaluate", command)
            self.assertNotIn("--config", command)
            self.assertNotIn("--max-problems", command)
            args.summary.write_bytes(summary.read_bytes())
            args.rows.write_bytes(rows_file.read_bytes())
            stdout.write("Evaluation time: 0s\n")
            if swap_during_launch:
                checkpoint.write_bytes(b"changed during the evaluator launch")
            return SimpleNamespace(returncode=0)

        with (patch("scripts.diagnostics.runtime.source_revision", return_value=REVISION),
              patch.object(d, "_official_target", return_value=(ident, {
                  "checkpoint": checkpoint, "metadata": meta_path, "tokenizer": tokenizer, "token_bytes": token_bytes})),
              patch.object(d, "_official_layout", return_value=LAYOUT),
              patch.object(d.subprocess, "run", side_effect=evaluator)):
            archived = d._capture_eval(args)
        launch = write_json(directory / "launch.json", archived)
        return {key: archived[key] for key in ("checkpoint_id", "run_id", "layout", "summary", "summary_sha256", "rows",
                                               "rows_sha256", "checkpoint_sha256", "metadata_sha256")} | {
            "checkpoint": str(checkpoint), "metadata": str(meta_path), "suite_dir": str(suite),
            "launch": {"receipt": str(launch), "receipt_sha256": d.sha256(launch)},
        }

    def _pair(self, rows, diagnosis=None):
        path = write_json(self.root / "pairs.json", {"schema_version": 1, "source_revision": REVISION,
            "panel_sha256": self.panel["panel_sha256"], "paired_seeds": [row["seed"] for row in rows], "pairs": rows})
        return d._paired(SimpleNamespace(released=self.released, manifest=self.manifest, panel="development",
                                         pairs=path, diagnosis=diagnosis, run_id="comparison"))

    def test_old_scores_refuse_replacement_weights_at_the_same_model_id(self):
        candidate = self._arm("candidate", lambda s, j: True)
        replacement = Path(candidate["checkpoint"])
        replacement.write_bytes(b"replacement weights at the same model:tag:step")
        candidate["checkpoint_sha256"] = d.sha256(replacement)
        with self.assertRaisesRegex(ValueError, "launch receipt does not bind"):
            self._pair([{"seed": 42, "reference": None, "candidate": candidate}])
        with self.assertRaisesRegex(ValueError, "resolved evaluation inputs changed"):
            self._arm("during_launch", lambda s, j: True, swap_during_launch=True)

    def test_cumulative_histogram_bootstrap_preserves_fixed_seed_draws(self):
        membership = self.panel["membership"]
        rows = [{(s, i): {"correct": (j + n) % 3 == 0} for s, ids in membership.items()
                 for j, i in enumerate(ids)} for n in range(3)]
        pairs = [(rows[0], rows[1]), (rows[0], rows[2])]
        rng = Random(8128)
        subset = {}
        for s, ids in membership.items():
            histogram = Counter(sum(b[s, i]["correct"] - a[s, i]["correct"] for a, b in pairs) for i in ids)
            values = sorted(histogram)
            subset[s] = [sum(rng.choices(values, [histogram[v] for v in values], k=len(ids))) / (len(ids) * len(pairs))
                         for _ in range(d.DRAW_COUNT)]
        expected = sorted(sum(draw) / 4 for draw in zip(*subset.values()))
        self.assertEqual(d._bootstrap(membership, pairs)["macro"], [d._quantile(expected, .025), d._quantile(expected, .975)])

    def test_seed_coupling_reuses_items_and_correct_macro_weights(self):
        changed = lambda s, j: s == "math/arithmetic" and j == 0
        receipt = self._pair([
            {"seed": 42, "reference": self._arm("ref", lambda s, j: False), "candidate": self._arm("win", changed)},
            {"seed": 137, "reference": self._arm("win137", changed), "candidate": self._arm("ref137", lambda s, j: False)},
        ])
        self.assertAlmostEqual(receipt["seeds"][0]["macro_delta"], 1 / 12)
        self.assertNotAlmostEqual(receipt["seeds"][0]["macro_delta"], 1 / sum(self.panel["counts"].values()))
        self.assertEqual(receipt["seeds"][0]["subsets"]["math/arithmetic"]["wins"], 1)
        self.assertEqual(receipt["seeds"][1]["subsets"]["math/arithmetic"]["losses"], 1)
        self.assertEqual(receipt["comparison"]["macro"], {"delta": 0, "item_interval_95": [0, 0]})
        self.assertEqual(receipt["comparison"]["training_seed_delta_range"], [-1 / 12, 1 / 12])

    def test_official_rows_reject_missing_and_duplicate_keys(self):
        entry = self._arm("arm", lambda s, j: False)
        rows = Path(entry["rows"])
        data = rows.read_bytes().splitlines(keepends=True)
        rows.write_bytes(b"".join(data[:-1]))
        with self.assertRaisesRegex(ValueError, "missing 1 frozen items"):
            d.read_official_rows(rows, self.panel)
        rows.write_bytes(b"".join(data + data[:1]))
        with self.assertRaisesRegex(ValueError, "duplicate item"):
            d.read_official_rows(rows, self.panel)

    def test_observable_failures_do_not_execute_or_guess_termination(self):
        code = {"family": "code", "correct": False, "over_allowance": False, "extracted": "raise RuntimeError('do not execute')"}
        self.assertEqual(d._failure(code), "other_boolean_failure")
        self.assertEqual(d._failure(dict(code, extracted="def bad(")), "syntactically_invalid_extracted_program")
        self.assertEqual(d._failure(dict(code, extracted="\n")), "empty_extracted_program")
        self.assertEqual(d._failure(dict(code, family="math", extracted=None)), "missing_extracted_number")
        self.assertEqual(d._failure(dict(code, family="math", extracted="3")), "wrong_extracted_number")
        self.assertEqual(d._failure(dict(code, over_allowance=True)), "over_allowance")

    def _round(self, receipt, arms, override=None, extra=None):
        from scripts.diagnostics.telemetry import _telemetry_command

        def slot(path, doc):
            write_json(path, doc)
            return {"receipt": str(path), "receipt_sha256": d.sha256(path)}
        rows = []
        paired_slot = slot(self.root / "contrast.json", receipt)
        for candidate, ref in arms:
            run = candidate["run_id"]
            checkpoint = candidate["checkpoint_id"]
            evidence = {"paired-eval": paired_slot}
            for tool in ("runtime", "replay", "exposure-pt", "telemetry"):
                if tool == "telemetry":
                    metrics = write_json(self.root / f"{run}-metrics.jsonl", {
                        "schema_version": 1, "tool": "telemetry", "launch_id": run, "run_id": run,
                        "stage": "base_train", "checkpoint_tag": run, "source_revision": REVISION,
                        "record_type": "step", "loop_index": 1, "completed_updates": 2, "status": "ok",
                        "optimizer_step_called": True, "overflow": False, "timing": {"step_wall": 1},
                        "charged_positions": 32, "loss_nats_sum": 64, "valid_targets": 32,
                    })
                    doc = _telemetry_command(SimpleNamespace(metrics=[metrics], log=None, stage=None, run_id=run))
                else:
                    doc = {"tool": tool, "schema_version": 1, "scope": "measured", "status": "ok", "run_id": run,
                           "source_revision": REVISION}
                if tool == "runtime":
                    doc["checkpoint"] = {"stage": "base", "tag": run, "step": 2, "model_sha256": candidate["checkpoint_sha256"],
                                         "meta_sha256": candidate["metadata_sha256"],
                                         "compute_ledger": d.read_object(Path(candidate["metadata"]))["compute_ledger"]}
                elif tool == "replay":
                    doc, observed = self._make_replay(candidate)
                elif tool == "exposure-pt":
                    doc = observed
                if override:
                    override(run, tool, doc)
                evidence[tool] = slot(self.root / f"{run}-{tool}.json", doc)
            rows.append({"checkpoint_id": checkpoint, "checkpoint_sha256": candidate["checkpoint_sha256"], "run_id": run,
                         "reference_checkpoint_id": ref["checkpoint_id"] if ref else None,
                         "reference_checkpoint_sha256": ref["checkpoint_sha256"] if ref else None,
                         "comparison_run_id": "comparison", "evidence": evidence,
                         "feasibility": {"legal": True, "reproducible": True, "selected_path_admitted": True}})
        config = write_json(self.root / "round.json", {"schema_version": 1, "source_revision": REVISION,
            "panel_sha256": self.panel["panel_sha256"], "trials": rows, **(extra or {})})
        return d._after_round(SimpleNamespace(round=config, released=self.released, run_id="round"))

    def _make_replay(self, ancestor):
        from scripts.diagnostics.exposure import _run_replay

        folder = Path(ancestor["checkpoint"]).parent
        run = ancestor["run_id"]
        model_hash = ancestor["checkpoint_sha256"]
        step = 2
        data = {"fineweb": "a" * 64}
        metadata = Path(ancestor["metadata"])
        (folder / "optim_000002_rank0.pt").touch()
        layout = {"seq_len": 8, "microbatch": 1, "world_size": 1, "accumulation": 1}
        inputs = {"mixture": [["fineweb", 1]], "sources": {key: {"fingerprint": fp} for key, fp in data.items()}}
        batch_digests = {str(i): {"x": str(i) * 64, "y": str(i + 1) * 64, "mask": None} for i in range(1, 3)}
        bytes_digest = d.digest_json(inputs)
        artifact = {
            "schema_version": 1, "scope": "measured emitted stock CPU loader prefix", "status": "ok",
            "tool": "exposure-pt", "stage": "base", "run_id": run, "source_revision": REVISION,
            "layout": layout, "inputs": inputs, "inputs_sha256": bytes_digest,
            "stream": {"min_batches_per_rank": 2, "training_comparable_through_batch": 2,
                       "stock_sft_completed_loop_steps_inferred": None, "per_rank": {"0": {"batch_digests": batch_digests}}},
        }
        trace = write_json(folder / "trace.json", artifact)
        consumed = write_json(folder / "consumed.json", {
            "schema_version": 1, "basis": "consumed", "stage": "base", "layout": layout, "run_id": run,
            "source_revision": REVISION, "inputs_sha256": bytes_digest, "completed_step": step,
            "checkpoint_meta_sha256": d.sha256(metadata), "checkpoint_model_sha256": model_hash,
            "rank": 0, "start_step": 0, "batch_digests": batch_digests,
        })
        with patch("scripts.diagnostics.exposure.source_revision", return_value=REVISION):
            result = _run_replay(SimpleNamespace(left=trace, right=trace, checkpoint_meta=metadata,
                                                 consumed_receipt=[consumed], run_id=run, expect="match"))
        self.assertEqual(result["status"], "ok")
        return result, artifact

    def test_bound_producers_recommend_only_preregistered_affordable_replication(self):
        a = self._arm("a", lambda s, j: s == "math/arithmetic" and j == 0)
        b = self._arm("b", lambda s, j: False)
        receipt = self._pair([{"seed": 42, "reference": b, "candidate": a}])
        receipt.update(contrast_id="shape", rung_id="anchor")
        path = write_json(self.root / "anchor.json", receipt)
        spend = {
            "contrast_id": "shape", "planned_seeds": [42, 137],
            "history": [{"rung_id": "anchor", "rung_index": 2, "calibrated": True, "receipt": str(path),
                         "receipt_sha256": d.sha256(path)}],
            "reserve": {"available_gpu_hours": 4, "available_calendar_hours": 10},
            "quotes": [{"contrast_id": "shape", "rung_id": "anchor", "seeds": [137], "gpu_hours": 3, "calendar_hours": 5}],
        }
        report = self._round(receipt, [(a, b), (b, a)], extra={"spending": spend})
        self.assertEqual(report["selected_checkpoint"], a["checkpoint_id"])
        self.assertEqual(report["audit_reference"], b["checkpoint_id"])
        self.assertEqual(report["next_experiment"]["branch"], "matched_replication")
        self.assertEqual(report["next_experiment"]["seed"], 137)
        self.assertEqual(report["spending_evidence"]["history"][0]["receipt_sha256"], d.sha256(path))
        spend["reserve"]["available_gpu_hours"] = 2
        refused = self._round(receipt, [(a, b), (b, a)], extra={"spending": spend})
        self.assertEqual(refused["selected_checkpoint"], a["checkpoint_id"])
        self.assertEqual(refused["next_experiment"]["branch"], "matched_bundle_unaffordable")

    def test_upgrading_and_replicating_use_distinct_action_quotes(self):
        for repeat_cost, higher_cost in ((2, 6), (6, 2)):
            with self.subTest(repeat_cost=repeat_cost, higher_cost=higher_cost):
                latest = {"rung_id": "anchor", "calibrated": True, "rung_index": 2,
                          "seed_deltas": {42: .05}, "macro_delta": .05, "item_interval_95": [.02, .1]}
                spending = {
                    "contrast_id": "model", "planned_seeds": [42, 137], "history": [latest],
                    "quotes": [
                        {"rung_id": "anchor", "seeds": [137], "gpu_hours": repeat_cost, "calendar_hours": 1},
                        {"rung_id": "higher", "seeds": [42, 137], "gpu_hours": higher_cost, "calendar_hours": 1},
                    ],
                    "next_rung": {"rung_id": "higher", "seeds": [42, 137]},
                    "reserve_after_release": {"available_gpu_hours": 4, "available_calendar_hours": 3},
                }
                result = d._spend_next(spending)
                self.assertEqual(result["proposal"]["rung_id"], "anchor")
                self.assertEqual(result["branch"], "matched_replication" if repeat_cost <= 4 else "matched_bundle_unaffordable")
                latest["seed_deltas"][137] = .05
                result = d._spend_next(spending)
                self.assertEqual(result["proposal"]["rung_id"], "higher")
                self.assertEqual(result["branch"], "consider_matched_higher_rung" if higher_cost <= 4 else "matched_bundle_unaffordable")

    def test_item_typed_assertion_and_format_observations_route_differently(self):
        a = self._arm("model", lambda subset, i: subset.startswith("math/"))
        b = self._arm("reference", lambda subset, i: subset == "code/mbpp_easy" and i == 0)
        pairs = [{"seed": 42, "candidate": a, "reference": b}]
        no_trace = self._round(self._pair(pairs), [(a, b), (b, a)])
        self.assertEqual(no_trace["next_experiment"]["branch"], "code_scorer_failure_unresolved")
        row = d.read_official_rows(Path(a["rows"]), self.panel)["code/mbpp_easy", self.panel["membership"]["code/mbpp_easy"][0]]
        for label, evidence, expected_parity, branch in (
            ("test_assertion_failure", {"execution": {"status": "observed", "exception_type": "AssertionError", "failure_origin": "test"}},
             "exact", "code_test_contract_regression"),
            ("execution_exception", {"execution": {"status": "observed", "exception_type": "NameError", "failure_origin": "test"}},
             "exact", "code_execution_regression"),
            ("unterminated_code_fence", {"parser": {"status": "observed", "format_observations": ["unterminated_code_fence"]}},
             "not_observed", "observed_extraction_regression"),
            ("observed_generation_cap", {"termination": {"status": "observed", "kind": "generation_cap", "terminal_token": None,
                                                          "steps": 8, "limit": 8, "limit_sources": ["remaining_context"]}},
             "not_observed", "response_fit_regression"),
            ("syntax_error", {"syntax": {"status": "observed", "kind": "syntax_error"}},
             "not_observed", "code_syntax_regression"),
        ):
            index_keys = {"schema_version": 1, "panel": "development", "panel_sha256": self.panel["panel_sha256"],
                          "source_revision": REVISION}
            trace = write_json(self.root / "trace.json", {**index_keys, "tool": "diagnosis-trace", "layout": LAYOUT,
                "checkpoint_id": a["checkpoint_id"], "checkpoint_sha256": a["checkpoint_sha256"], "metadata_sha256": a["metadata_sha256"],
                "official_launch_sha256": a["launch"]["receipt_sha256"], "official_rows_sha256": a["rows_sha256"],
                "official_summary_sha256": a["summary_sha256"], "official_row": row,
                "replayed_official_row": row if expected_parity == "exact" else None,
                "replayed_generation_row": {k: row[k] for k in d._GENERATION_ROW_FIELDS},
                "generation_parity": "exact", "scorer_parity": expected_parity,
                "parity": expected_parity, "observed_labels": [label], "evidence": evidence})
            index = write_json(self.root / "diagnosis.json", {**index_keys, "tool": "diagnose", "status": "ok",
                "observations": [{"trace": str(trace), "trace_sha256": d.sha256(trace)}]})
            receipt = self._pair(pairs, diagnosis=index)
            self.assertEqual(receipt["diagnoses"]["items"][0]["id"], row["id"])
            report = self._round(receipt, [(a, b), (b, a)])
            self.assertEqual(report["next_experiment"]["branch"], branch)
            self.assertEqual(report["selected_checkpoint"], a["checkpoint_id"])

    def test_mixed_loop_target_flips_route_despite_equal_aggregate_accuracy(self):
        import torch
        from scripts.diagnostics.probes import compare_loop

        class Loop(torch.nn.Module):
            config = SimpleNamespace(sequence_len=8, vocab_size=3)

            def diagnostic_loop_logits(self, tokens, passes):
                logits = torch.zeros(*tokens.shape, 3, device=tokens.device)
                logits[..., passes] = 5.0
                return logits

            def forward(self, tokens):
                return self.diagnostic_loop_logits(tokens, passes=2)

        examples = [{"id": "composition", "tokens": [0, 1, 2], "mask": [0, 1, 1]}]
        frozen = write_json(self.root / "loop-examples.json", examples)
        checkpoint = {"model_sha256": "a" * 64, "meta_sha256": "b" * 64}
        loop = compare_loop(Loop(), examples, "cpu")
        loop.update(source_revision=REVISION, checkpoint=checkpoint, example_source={"sha256": d.sha256(frozen)})
        bound = d._loop_evidence(self.root, {"examples": str(frozen), "examples_sha256": d.sha256(frozen)}, loop, checkpoint)
        self.assertEqual(bound["effect"], "mixed_target_flips")
        self.assertEqual(bound["examples"][0]["wrong_to_correct_targets"], 1)
        self.assertEqual(bound["examples"][0]["correct_to_wrong_targets"], 1)
        focus = {"findings": [f"loop_{bound['effect']}"], "missing_evidence": [], "exclusions": []}
        self.assertEqual(d._next_experiment([focus], None, focus)["branch"], "loop_mixed_target_flips")

    def test_only_consumed_matched_endpoints_justify_position_matched_followup(self):
        left, right = "base:left:2", "base:right:3"
        records = [{"checkpoint_id": i, "reference_checkpoint_id": ref, "lineage_checkpoint_pins": {
                       i: {"model_sha256": char * 64, "meta_sha256": "d" * 64}},
                    "findings": [], "missing_evidence": [], "exclusions": []}
                   for i, ref, char in ((left, right, "a"), (right, left, "b"))]
        endpoints = {side: {"checkpoint_id": route["checkpoint_id"], "source_revision": REVISION,
                            "checkpoint": route["lineage_checkpoint_pins"][route["checkpoint_id"]],
                            "charged_positions": n, "endpoint": {"totals": {"padded_positions": n}}}
                     for route, side, n in zip(records, ("left", "right"), (16, 24), strict=True)}
        receipt = {"tool": "exposure-match", "schema_version": 1, "status": "ok", "stage": "base", "run_id": "match",
                   "source_revision": REVISION, "arms": endpoints, "endpoint_evidence_scope": "matched_to_consumed_receipts",
                   "matched_flops": {"within_tolerance": True}, "shared_prefix": {"complete": True,
                       "comparison": {"result": "match"}, "scope": "matched_to_consumed_receipts"},
                   "endpoint_delta": {"padded_positions_delta": 8, "sft_masks": {}, "sources": {
                       "web": {"repeat_placement_share": {"expected_count_delta_at_left_rate": 1, "count_delta_beyond_left_rate": 3}}}},
                   "extensions_from_shared_prefix": {}, "follow_up": {"recommendation": "matched_position_contrast"}}
        path = self.root / "matched.json"
        for current, branch in ((receipt, "matched_position_contrast"),
                                (dict(receipt, endpoint_evidence_scope="emitted_or_unobserved"), "matched_exposure_unresolved")):
            write_json(path, current)
            match = d._matched_exposures(self.root, [{"run_id": "match", "receipt": str(path),
                                         "receipt_sha256": d.sha256(path)}], records, REVISION, {})
            self.assertEqual(match[0]["endpoint_delta"]["padded_positions_delta"], 8)
            self.assertEqual(d._next_experiment(records, None, records[1], match)["branch"], branch)

    def test_native_fixed_rl_metadata_can_freeze_using_parent_replay(self):
        from scripts.diagnostics.probes import _rl_command

        parent_metadata = self._base_meta("parent", 80)
        parent = self._arm("parent", lambda s, i: False, metadata=parent_metadata)
        ledger = {"train_flops": 100, "stages": [*parent_metadata["compute_ledger"]["stages"],
            {"stage": "rl", "model_tag": "child", "step": 2, "flops": 20, "rollout_flops": 5,
             "math_tokens": 1024.0, "code_tokens": 0.0, "parent": parent["checkpoint_id"],
             "data": {"rl": {"fixed_math": "b" * 64}}},
        ]}
        child = self._arm("child", lambda s, i: True, stage="rl", metadata={"model_config": {}, "compute_ledger": ledger})
        paired = self._pair([{"seed": 42, "reference": parent, "candidate": child}])
        replay, exposure = self._make_replay(parent)
        native_meta = Path(child["metadata"])
        rl = _rl_command(SimpleNamespace(observations=None, log=None, metadata=native_meta, run_id="child"))
        self.assertEqual(rl["status"], "partial")  # No trajectory data was captured.
        runtime = {"schema_version": 1, "tool": "runtime", "status": "ok", "run_id": "child", "source_revision": REVISION,
                   "checkpoint": {"stage": "rl", "tag": "child", "step": 2, "model_sha256": child["checkpoint_sha256"],
                                  "meta_sha256": d.sha256(native_meta), "compute_ledger": ledger}}
        slots = {}
        for tool, receipt in (("runtime", runtime), ("rl-probe", rl), ("replay", replay), ("exposure-pt", exposure), ("paired-eval", paired)):
            path = write_json(self.root / f"{tool}.json", receipt)
            slots[tool] = {"receipt": str(path), "receipt_sha256": d.sha256(path)}
        slots["replay"].update(run_id="parent", checkpoint_id=parent["checkpoint_id"], checkpoint_sha256=parent["checkpoint_sha256"])
        slots["replay"].update({k: parent[k] for k in ("checkpoint", "metadata", "metadata_sha256")})
        slots["exposure-pt"]["run_id"] = "parent"
        trial = {"checkpoint_id": child["checkpoint_id"], "checkpoint_sha256": child["checkpoint_sha256"], "run_id": "child",
                 "reference_checkpoint_id": parent["checkpoint_id"], "reference_checkpoint_sha256": parent["checkpoint_sha256"],
                 "comparison_run_id": "comparison", "evidence": slots,
                 "feasibility": {"legal": True, "reproducible": True, "selected_path_admitted": True}}
        config = {"schema_version": 1, "source_revision": REVISION, "panel_sha256": self.panel["panel_sha256"], "trials": [trial]}
        path = write_json(self.root / "round.json", config)
        args = SimpleNamespace(round=path, released=self.released, run_id="round")
        report = d._after_round(args)
        self.assertEqual(report["selected_checkpoint"], child["checkpoint_id"])
        self.assertNotIn("rl_ledger_binding", report["trials"][0]["missing_evidence"])
        self.assertIsNone(report["audit_reference"])  # The parent's separate feasibility was not supplied.
        rl["sources"]["metadata"]["sha256"] = "0" * 64
        rl_receipt = write_json(Path(slots["rl-probe"]["receipt"]), rl)
        slots["rl-probe"]["receipt_sha256"] = d.sha256(rl_receipt)
        write_json(path, config)
        with self.assertRaisesRegex(ValueError, "D06 metadata hash differs from D01"):
            d._after_round(args)
        # The real D04 verifier can attest a different file under the same stage/tag/step;
        # it still cannot be substituted for the selected child's ancestor.
        rl["sources"]["metadata"]["sha256"] = d.sha256(native_meta)
        write_json(rl_receipt, rl)
        slots["rl-probe"]["receipt_sha256"] = d.sha256(rl_receipt)
        wrong_metadata = self._base_meta("parent", 81)
        write_json(Path(parent["metadata"]), wrong_metadata)
        alternate = dict(parent, metadata_sha256=d.sha256(Path(parent["metadata"])))
        alternate_replay, _ = self._make_replay(alternate)
        replay_path = write_json(Path(slots["replay"]["receipt"]), alternate_replay)
        slots["replay"].update(metadata_sha256=alternate["metadata_sha256"], receipt_sha256=d.sha256(replay_path))
        write_json(path, config)
        with self.assertRaisesRegex(ValueError, "D04 ancestor metadata differs from the child ledger prefix"):
            d._after_round(args)

    def test_score_wins_despite_zero_item_lower_bound_and_failed_arm_is_excluded(self):
        a = self._arm("a", lambda s, j: s == "code/mbpp_easy" and j == 0)
        b = self._arm("b", lambda s, j: False)
        receipt = self._pair([{"seed": 42, "reference": b, "candidate": a}])
        receipt["comparison"]["macro"]["item_interval_95"] = [-.01, .1]
        self.assertEqual(self._round(receipt, [(a, b), (b, a)])["selected_checkpoint"], a["checkpoint_id"])
        failed = lambda run, tool, doc: doc.update(status="failed") if (run, tool) == ("a", "runtime") else None
        report = self._round(receipt, [(a, b), (b, a)], failed)
        self.assertEqual(report["selected_checkpoint"], b["checkpoint_id"])
        self.assertIsNone(report["audit_reference"])
        self.assertIn("runtime_failure", report["trials"][0]["exclusions"])
        self.assertEqual(report["next_experiment"]["branch"], "parity_failure")

    def test_singleton_has_no_audit_reference_and_receipt_mismatch_refused(self):
        arm = self._arm("a", lambda s, j: False)
        receipt = self._pair([{"seed": 42, "reference": None, "candidate": arm}])
        self.assertIsNone(receipt["comparison"])
        report = self._round(receipt, [(arm, None)])
        self.assertEqual(report["selected_checkpoint"], arm["checkpoint_id"])
        self.assertIsNone(report["audit_reference"])
        mismatch = lambda run, tool, doc: doc.update(source_revision="other") if tool == "replay" else None
        with self.assertRaisesRegex(ValueError, "source revision mismatch"):
            self._round(receipt, [(arm, None)], mismatch)

    def test_cli_emits_one_json_receipt_and_clean_input_error(self):
        from scripts.diagnostics.__main__ import main

        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            self.assertEqual(main(["--run-id", "test", "partition", "--released", str(self.released)]), 0)
            self.assertEqual(main(["--run-id", "test", "partition", "--released", str(self.root / "missing")]), 2)
        self.assertEqual(json.loads(stdout.getvalue())["tool"], "partition")
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_explicit_official_launch_refuses_missing_isolation_before_any_run(self):
        with patch.object(d.subprocess, "run") as launch:
            with self.assertRaisesRegex(ValueError, "isolated-offline"):
                d._capture_eval(SimpleNamespace(execute=True, isolated_offline=False))
        launch.assert_not_called()

    def test_full_suite_refuses_pre_freeze_before_starting_evaluator(self):
        with patch.object(d.subprocess, "run") as launch:
            with self.assertRaisesRegex(ValueError, "full evaluation requires a pinned development freeze"):
                d._capture_eval(SimpleNamespace(execute=True, isolated_offline=True, world_size=1, panel="full",
                                                checkpoint_id=None, submission=None, freeze=None, freeze_sha256=None))
        launch.assert_not_called()

    def test_full_suite_accepts_exact_winner_and_documented_fallback_only(self):
        for tag in ("selected", "fallback"):
            self._arm(tag, lambda s, i: False, full_authorization=tag)
            capture = d.read_object(self.root / tag / "launch.json")
            self.assertEqual(capture["freeze_sha256"], d.sha256(self.root / tag / "freeze.json"))
        with self.assertRaisesRegex(ValueError, "does not contain the frozen development winner"):
            self._arm("unselected", lambda s, i: True, full_authorization="unselected")
        self.assertFalse((self.root / "unselected" / "captured.log").exists())

    def test_stable_modified_scorer_is_refused_before_any_launch(self):
        scorer = self.root / "modified" / "scripts" / "evaluate.py"
        scorer.parent.mkdir(parents=True)
        scorer.write_text("print('different evaluator')\n", encoding="utf-8")
        verify = d.check_course_files
        with (patch.object(d, "check_course_files", side_effect=lambda paths: verify(("scripts/evaluate.py",), root=scorer.parent.parent)),
              patch("scripts.diagnostics.runtime.source_revision", return_value=REVISION),
              patch.object(d.subprocess, "run") as launch):
            with self.assertRaisesRegex(ValueError, "protected course source differs"):
                d._capture_eval(SimpleNamespace(execute=True, isolated_offline=True, world_size=1, panel="development",
                                                checkpoint_id=None, submission=None))
        launch.assert_not_called()
