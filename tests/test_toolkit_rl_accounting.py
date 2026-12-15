"""Exercise accounting and development qualification without real data, rewards or GPU runs.

The native renderer and bounded stock engine tests use synthetic inputs on CPU.
"""

import json
import os
import subprocess
import tempfile
import unittest
from builtins import open as open_file
from contextlib import ExitStack
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace as NS
from typing import ClassVar
from unittest.mock import patch

from scripts.diagnostics import decision, probes, release
from scripts.diagnostics import rl_accounting as accounting


class FullRLAccountingTest(unittest.TestCase):
    CONFIG: ClassVar[dict[str, int]] = {"sequence_len": 24, "n_embd": 8, "n_head": 2, "n_layer": 2}
    WINDOWS: ClassVar[list[int]] = [4, 24]
    ATTENDED_KEYS = (5, 24)
    WEIGHTS = 120
    UNIT = 6 * WEIGHTS + 12 * CONFIG["n_embd"] * sum(ATTENDED_KEYS)
    STEPS, WORLD = 35, 2
    SAVE_EVERY = 34

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.traces = self.base / "capture"
        self.traces.mkdir()
        self.final_id = f"rl:candidate:{self.STEPS}"
        self.parent_id = "rl:prior:40"
        self.parent = self.base / "parent"
        self.parent.mkdir()
        self.final = self.base / "chatrl_checkpoints" / "candidate"
        self.final.mkdir(parents=True)
        self.parent_model = self.parent / "model_000040.pt"
        self.parent_model.write_bytes(b"synthetic weights marker; never deserialized")
        self.parent_meta_path = self.parent / "meta_000040.json"
        self.parent_meta = {
            "model_config": self.CONFIG,
            "compute_ledger": {"stages": [
                {"stage": "base_train", "model_tag": "base", "step": 5, "uid": "a" * 32, "flops": 100000},
                {"stage": "sft", "model_tag": "sft", "step": 6, "uid": "b" * 32, "flops": 10000},
                {"stage": "rl", "model_tag": "prior", "step": 40, "uid": "c" * 32, "flops": 1000,
                 "math_tokens": 10, "code_tokens": 0, "rollout_flops": 500, "parent": "sft:sft:6"},
            ], "train_flops": 111000},
        }
        self.parent_meta_path.write_bytes(accounting._encode(self.parent_meta))
        self.final_model = self.final / f"model_{self.STEPS:06d}.pt"
        self.final_meta_path = self.final / f"meta_{self.STEPS:06d}.json"
        self.model = {"config": self.CONFIG, "windows_left_distance": self.WINDOWS, "official_matmul_parameters": self.WEIGHTS}
        self.data = {"gsm8k": "1" * 64, "tinygsm": "2" * 64, "mbpp": "3" * 64}
        self.rank_geometry = [self.geometry(rank) for rank in range(self.WORLD)]
        self.debit = sum(sum(item[2]) for item in self.rank_geometry)
        self.budget = {"math": 18 * self.debit - 1, "code": 17 * self.debit - 2}
        self.launch = {
            "schema_version": 1, "run_id": "synthetic-accounting", "source_revision": accounting.source_revision(),
            "parent_checkpoint_id": self.parent_id,
            "parent_metadata_sha256": accounting.sha256_file(self.parent_meta_path), "tokenizer_sha256": "4" * 64,
            "output_tag": "candidate", "world_size": self.WORLD, "budget": self.budget, "data_fingerprints": self.data,
            "save_every": self.SAVE_EVERY,
        }
        self.populate_trace()

    def populate_trace(self, *, capture=False):
        self.core = accounting._origin(self.launch, capture=capture)
        self.extrema = {name: {"rows": 1000, "min_prompt": 3, "max_prompt": 5} for name in self.data}
        inherited = self.parent_meta["compute_ledger"]["train_flops"]
        self.preflight = {
            "schema_version": 1, "tool": "rl-accounting-preflight", "status": "ok", "scope": accounting.PREFLIGHT_SCOPE,
            "run_id": self.launch["run_id"], "launch_sha256": accounting._sha(accounting._encode(self.core)),
            "source_revision": self.launch["source_revision"], "course_revision": self.core["course_revision"],
            "editable_model_sha256": self.core["editable_model_sha256"],
            "extrema": self.extrema, "model": self.model, "inherited_flops": inherited,
            "bound": accounting._upper_bound(self.launch, self.extrema, self.model, inherited),
        }
        self.launch_path = self.base / "launch.json"
        self.launch_path.write_bytes(accounting._encode(self.launch))
        self.preflight_path = self.base / "preflight.json"
        self.preflight_path.write_bytes(accounting._encode(self.preflight))
        self.origin = accounting._capture_origin(self.core, self.preflight, accounting.sha256_file(self.preflight_path))
        (self.traces / "origin.json").write_bytes(accounting._encode(self.origin))
        def opened(path, *args, **kwargs):
            if Path(path).suffix == ".pt":
                self.fail(f"observer opened checkpoint payload: {path}")
            return open_file(path, *args, **kwargs)

        with patch("builtins.open", opened):
            self.capture()
        self.reseal()

    def geometry(self, rank):
        groups = 16 // self.WORLD
        prompts = [3 if (i + rank) % 2 else 5 for i in range(groups)]
        decode = [1 + (i + rank) % 3 for i in range(groups)]
        rows = [p + 1 + (d - 1 if i == 15 else 0) for p, d in zip(prompts, decode) for i in range(16)]
        sorted_rows = sorted(rows)
        padded = [32 * (n - 1) for n in sorted_rows[31::32]]
        return prompts, decode, rows, padded

    def generation_charge(self, prompt, decode):
        def count_token(context):
            return 2 * self.WEIGHTS + 4 * self.CONFIG["n_embd"] * sum(min(w, context) for w in self.ATTENDED_KEYS)

        return (sum(count_token(s) for s in range(1, prompt + 1))
                + 16 * sum(count_token(s) for s in range(prompt + 1, prompt + decode + 1)))

    def capture(self):
        """Drive the observer callback at the stock source anchors with synthetic lengths."""
        rank_rollout = [sum(self.generation_charge(p, d) for p, d in zip(prompts, decode))
                        for prompts, decode, _, _ in self.rank_geometry]
        rank_policy = [self.UNIT * sum(item[3]) for item in self.rank_geometry]
        self.rollout = self.STEPS * sum(rank_rollout)
        self.policy = self.STEPS * sum(rank_policy)
        domains = {"math": 0, "code": 0}
        model = NS(config=NS(**self.CONFIG), window_sizes=[(w, 0) for w in self.WINDOWS],
                   num_matmul_params=lambda: self.WEIGHTS)
        rl = NS(PROBLEMS_PER_STEP=16, NUM_SAMPLES=16, TRAIN_ROWS=32, MAX_NEW_TOKENS=256)
        parent_ledger = self.parent_meta["compute_ledger"]
        with ExitStack() as stack:
            self.saves = {}
            observers = [accounting._Observer(self.origin, self.traces, stack, base=self.base, checkpoint_dir=self.final)
                         for _ in range(self.WORLD)]
            anchors = {name: line for line, name in observers[0].anchors.items()}
            stock_frame = NS(f_code=NS(co_name="<module>", co_filename=str(accounting.STOCK)))
            batch_frame = NS(f_code=NS(co_name="take", co_filename=str(accounting.STREAM)))
            save_frame = NS(f_code=NS(co_name="save", co_filename=str(accounting.STOCK)))

            def emit(observer, marker, **values):
                stock_frame.f_lineno, stock_frame.f_locals = anchors[marker], values
                observer.dispatch(stock_frame, "call", None)(stock_frame, "line", None)

            for rank, observer in enumerate(observers):
                observer.parent_ledger = parent_ledger
                emit(observer, "load")
                emit(observer, "start", ddp_rank=rank, ddp_world_size=self.WORLD, budget=self.budget,
                     data_fingerprints=self.data, parent_ledger=parent_ledger, output_tag="candidate", rl=rl, model=model)
            for step in range(1, self.STEPS + 1):
                # Compute the fixture's schedule independently with integer cross-products.
                if domains["code"] >= self.budget["code"] or (domains["math"] < self.budget["math"]
                        and domains["math"] * self.budget["code"] <= domains["code"] * self.budget["math"]):
                    domain = "math"
                else:
                    domain = "code"
                domains[domain] += self.debit
                multiplier = 1.0 - min(1.0, sum(domains.values()) / sum(self.budget.values()))
                optimizer = NS(param_groups=[{"initial_lr": rate, "lr": rate * multiplier} for rate in (0.01, 0.005)])
                sources = ("gsm8k",) if domain == "math" else ("tinygsm", "mbpp")
                problems = [{"id": f"{sources[i % len(sources)]}/{step * 16 + i}"} for i in range(16)]
                for rank, observer in enumerate(observers):
                    prompts, decode, rows, padded = self.rank_geometry[rank]
                    observer.dispatch(batch_frame, "call", None)(batch_frame, "return", problems)
                    emit(observer, "generation", prompts=[range(n) for n in prompts], decode_steps=decode,
                         problems=problems[rank::self.WORLD])
                    rows_with_masks = []
                    for i, n in enumerate(rows):
                        # Both ranks have supervised targets; only rank one gets centered credit.
                        valid = 1 + int(rank == 1 and n - prompts[i // 16] > 1)
                        mask = [0] * (n - valid) + [1] * valid
                        advantage = ((15 if i % 16 == 0 else -1) / 16) if rank == 1 else 0.0
                        rows_with_masks.append((range(n), mask, advantage))
                    emit(observer, "rows", rows=rows_with_masks)
                    for n in padded:
                        emit(observer, "batch", inputs=NS(numel=lambda n=n: n))
                    emit(observer, "lr", optimizer=optimizer)
                    emit(observer, "step", step=step, domain=domain, num_tokens=sum(rows), done=domains,
                         num_valid=sum(sum(mask[1:]) for _, mask, _ in rows_with_masks),
                         flops={"rollouts": float(rank_rollout[rank] * step), "policy_gradient": float(rank_policy[rank] * step)})
                if step % self.SAVE_EVERY == 0 or step == self.STEPS:
                    stage = {"stage": "rl", "model_tag": "candidate", "step": step, "uid": f"{step:032x}", "run": "dummy",
                             "parent": self.parent_id, "data": {"rl": self.data}, "flops": float(step * sum(rank_rollout + rank_policy)),
                             "rollout_flops": float(step * sum(rank_rollout)), **{f"{d}_tokens": n for d, n in domains.items()}}
                    meta = {"model_config": self.CONFIG, "compute_ledger": {"stages": [*parent_ledger["stages"], stage],
                            "train_flops": parent_ledger["train_flops"] + stage["flops"]}}
                    identity = f"rl:candidate:{step}"
                    model_path, meta_path = accounting._paths(self.base, identity)
                    model_path.write_bytes(f"synthetic weights at save {step}; never deserialized".encode())
                    meta_path.write_bytes(accounting._encode(meta))
                    binding = [identity, accounting.sha256_file(meta_path)]
                    self.saves[step] = (stage, meta, binding)
                    save_frame.f_locals = {"step": step}
                    for observer in observers:
                        observer.dispatch(save_frame, "call", None)(save_frame, "return", None)
            self.stage, self.final_meta, self.final_pin = self.saves[self.STEPS]
            self.terminal_domain = domain
            for observer in observers:
                emit(observer, "saved", step=self.STEPS)
                self.assertTrue(observer.saved)
                observer.writer.finish(observer.step, observer.flush_save())

    def reseal(self):
        self.manifest = self.traces / "manifest.json"
        self.manifest.unlink(missing_ok=True)
        receipt = accounting._seal(NS(command="rl-accounting-seal", run_id=self.launch["run_id"],
                                      launch=self.launch_path, capture_dir=self.traces))
        self.assertEqual(receipt["manifest_sha256"], accounting.sha256_file(self.manifest))

    def verify(self, **overrides):
        arguments = {"source_revision": self.launch["source_revision"], "checkpoint_id": self.final_id,
                         "metadata_sha256": self.final_pin[1], "metadata": self.final_meta,
                         "parent_checkpoint_id": self.parent_id,
                         "parent_metadata_sha256": self.launch["parent_metadata_sha256"], "parent_metadata": self.parent_meta,
                         "model": self.model, "world_size": self.WORLD}
        arguments["manifest_sha256"] = accounting.sha256_file(self.manifest)
        return accounting.verify_lineage(self.manifest, **(arguments | overrides))

    def change_rank(self, fn, rank=0, *, reseal=True):
        path = accounting._rank_path(self.traces, rank)
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        fn(rows)
        path.write_bytes(b"".join(accounting._encode(row) + b"\n" for row in rows))
        if reseal:
            self.reseal()

    def estimator(self, step):
        _, _, binding = self.saves[step]
        runtime = self.base / "runtime.json"
        runtime.write_bytes(accounting._encode({
            "schema_version": 1, "tool": "runtime", "status": "ok", "source_revision": self.launch["source_revision"],
            "checkpoint": {"meta_sha256": binding[1],
                           "stage": "rl", "tag": "candidate", "step": step},
            "model": self.model, "ledger_semantics": {"stage_flops_per_padded_position": self.UNIT},
            "counts": {"train": {"official_estimate_flops": self.UNIT * 8,
                                 "reconciled_within_tolerance": True, "unreconciled_flops": 0}},
            "runtime": {"length": 8},
        }))
        return runtime

    def release_proof(self, step, *, full_stream=True):
        stage, meta, binding = self.saves[step]
        runtime = self.estimator(step)
        descriptor = {"estimator": {"receipt": runtime.name, "receipt_sha256": accounting.sha256_file(runtime)},
                      "rl_accounting": {"manifest": str(self.manifest.relative_to(self.base)),
                                        "manifest_sha256": accounting.sha256_file(self.manifest)}}
        observed = {"checkpoint_id": binding[0], "metadata_sha256": binding[1],
                    "model_config": self.CONFIG, "layout": {"world_size": self.WORLD}}
        parent = {"checkpoint_id": self.parent_id, "metadata_sha256": self.launch["parent_metadata_sha256"]}
        if not full_stream:
            del descriptor["rl_accounting"]
        return release._compute_proof(self.base, stage, descriptor, self.launch["source_revision"], observed, meta,
                                      {"tokenizer_sha256": self.launch["tokenizer_sha256"]}, parent=parent,
                                      parent_meta=self.parent_meta)

    def test_real_producer_at_35_steps_connects_to_release(self):
        proof = self.release_proof(self.STEPS)
        self.assertEqual(proof["steps"], 35)
        self.assertEqual(proof["domain_tokens"], {"math": self.budget["math"] + 1, "code": self.budget["code"] + 2})
        self.assertEqual(proof["domain_overshoot_tokens"], {"math": 1, "code": 2})
        self.assertEqual(proof["rollout_flops"], self.rollout)
        self.assertEqual(proof["policy_gradient_flops"], self.policy)
        self.assertEqual(proof["flops"], self.rollout + self.policy)
        self.assertIs(type(proof["flops"]), int)
        self.assertIsNone(self.release_proof(self.STEPS, full_stream=False))

    def credit_probe(self, receipt, *, sha=None):
        path = self.base / "verified.json"
        path.write_bytes(accounting._encode(receipt))
        return probes._rl_command(NS(accounting=path, accounting_sha256=sha or accounting.sha256_file(path),
                                     run_id=self.launch["run_id"], observations=None, log=None, metadata=None))

    def audit_receipt(self):
        return accounting._audit(NS(command="rl-accounting", run_id=self.launch["run_id"],
                                       checkpoint=self.final_model, metadata=self.final_meta_path,
                                       manifest=self.manifest, manifest_sha256=accounting.sha256_file(self.manifest),
                                       parent_checkpoint=self.parent_model, parent_metadata=self.parent_meta_path,
                                       estimator=self.estimator(self.STEPS)))

    def test_audit_reads_each_metadata_snapshot_once_and_never_opens_weights(self):
        paths = (self.final_meta_path, self.parent_meta_path)
        first_reads = {path: path.read_bytes() for path in paths}
        reads = dict.fromkeys(paths, 0)
        open_path = Path.open

        def opened(path, *args, **kwargs):
            if Path(path).suffix == ".pt":
                self.fail(f"audit opened checkpoint payload: {path}")
            if path not in first_reads:
                return open_path(path, *args, **kwargs)
            reads[path] += 1
            return BytesIO(first_reads[path] if reads[path] == 1 else b"{\"changed\": true}")

        def builtin_opened(path, *args, **kwargs):
            if Path(path).suffix == ".pt":
                self.fail(f"audit opened checkpoint payload: {path}")
            return open_file(path, *args, **kwargs)

        with patch.object(Path, "open", opened), patch("builtins.open", builtin_opened):
            proof = self.audit_receipt()
        self.assertEqual(reads, dict.fromkeys(paths, 1))
        self.assertEqual(proof["metadata_sha256"], self.final_pin[1])

    def test_pinned_d06_accounting_credit_needs_no_tokens_and_excludes_zero_lr(self):
        receipt = self.audit_receipt()
        probe = self.credit_probe(receipt)
        self.assertEqual((probe["scope"], probe["status"]), (accounting.CREDIT_SCOPE, "ok"))
        self.assertEqual(probe["steps"], [])
        domains = probe["domains"]
        self.assertEqual(sum(row["updates"] for row in domains.values()), self.STEPS)
        self.assertEqual(sum(row["positive_lr_updates"] for row in domains.values()), self.STEPS - 1)
        self.assertEqual(sum(row["positive_lr_nonzero_credit_updates"] for row in domains.values()), self.STEPS - 1)
        rank_one_prompts, _, rank_one_rows, _ = self.rank_geometry[1]
        per_step_credit = sum(1 + (n - rank_one_prompts[i // 16] > 1) for i, n in enumerate(rank_one_rows))
        self.assertEqual(sum(row["nonzero_credit_targets"] for row in domains.values()), self.STEPS * per_step_credit)
        self.assertEqual(sum(row["valid_targets"] for row in domains.values()),
                         self.STEPS * (len(self.rank_geometry[0][2]) + per_step_credit))
        self.assertEqual(sum(row["positive_lr_nonzero_credit_targets"] for row in domains.values()),
                         (self.STEPS - 1) * per_step_credit)
        with self.assertRaisesRegex(ValueError, "accounting digest"):
            self.credit_probe(receipt, sha="0" * 64)
        del receipt["trajectory_credit"]
        unobserved = self.credit_probe(receipt)
        self.assertEqual(unobserved["trajectory_credit"], "not_observed")
        self.assertEqual(unobserved["domains"], {d: dict.fromkeys(accounting.CREDIT_FIELDS) for d in accounting.DOMAINS})

    def test_completed_both_domain_zero_credit_is_preserved_as_full_stream(self):
        def zero_advantages(records):
            for row in records:
                if row[1] in accounting.DOMAINS:
                    row[11][1] = [0] * len(row[11][1])

        for rank in range(self.WORLD):
            self.change_rank(zero_advantages, rank=rank)
        proof = self.verify()
        self.assertEqual(proof["scope"], accounting.FULL_STREAM_SCOPE)
        self.assertTrue(proof["selected_checkpoint_is_terminal"])
        self.assertEqual(proof["remaining_budget_tokens"], {"math": 0, "code": 0})
        for domain in accounting.DOMAINS:
            counts = proof["trajectory_credit"]["domains"][domain]
            self.assertGreater(counts["updates"], 0)
            self.assertGreater(counts["valid_targets"], 0)
            self.assertEqual(counts["nonzero_credit_targets"], 0)
            self.assertEqual(counts["positive_lr_nonzero_credit_targets"], 0)

    def test_verified_credit_binds_exact_ledger_and_metadata_in_round_consumer(self):
        # Give math zero centered advantage and run the normal capture and reduction.
        def zero_math_advantages(records):
            for row in records:
                if row[1] == "math":
                    row[11][1] = [0] * len(row[11][1])

        for rank in range(self.WORLD):
            self.change_rank(zero_math_advantages, rank=rank)
        receipt = self.audit_receipt()
        probe = self.credit_probe(receipt)
        self.assertEqual(probe["ledger"], self.stage)
        runtime = {"schema_version": 1, "tool": "runtime", "status": "ok", "run_id": self.launch["run_id"],
                   "source_revision": self.launch["source_revision"],
                   "checkpoint": {"stage": "rl", "tag": "candidate", "step": self.STEPS,
                                  "meta_sha256": self.final_pin[1],
                                  "compute_ledger": self.final_meta["compute_ledger"]}}
        trial = {"checkpoint_id": self.final_id, "metadata_sha256": self.final_pin[1], "run_id": self.launch["run_id"],
                 "feasibility": {"legal": True, "reproducible": True, "selected_path_admitted": True}, "evidence": {}}

        def reduce_round(current):
            for item in (current, runtime):
                path = self.base / f"{item['tool']}.json"
                path.write_bytes(accounting._encode(item))
                trial["evidence"][item["tool"]] = {"receipt": path.name, "receipt_sha256": accounting.sha256_file(path)}
            result, _ = decision._trial(self.base, trial, self.launch["source_revision"], {}, {})
            return result

        record = reduce_round(probe)
        self.assertNotIn("rl_ledger_binding", record["missing_evidence"])
        self.assertIn("math_no_positive_lr_credit_intersection", record["findings"])
        self.assertNotIn("code_no_positive_lr_credit_intersection", record["findings"])
        with self.assertRaises(ValueError):
            reduce_round(dict(probe, metadata_sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "D06 fixed RL ledger differs"):
            reduce_round(dict(probe, ledger=dict(probe["ledger"], uid="f" * 32)))
        unbound = dict(probe)
        del unbound["checkpoint_id"]
        record = reduce_round(unbound)
        self.assertIn("rl_ledger_binding", record["missing_evidence"])
        self.assertNotIn("math_no_positive_lr_credit_intersection", record["findings"])
        with self.assertRaisesRegex(ValueError, "selected ledger does not match"):
            self.credit_probe(dict(receipt, ledger=dict(receipt["ledger"], math_tokens=0)))
        self.assertNotIn("math_no_positive_lr_credit_intersection",
                         reduce_round(dict(probe, scope="derived_from_observed_trajectory_prefix"))["findings"])

    def test_release_prices_actual_intermediate_save_in_finished_run(self):
        proof = self.release_proof(self.SAVE_EVERY)
        self.assertFalse(proof["selected_checkpoint_is_terminal"])
        self.assertEqual((proof["steps"], proof["terminal_steps"]), (self.SAVE_EVERY, self.STEPS))
        self.assertEqual(proof["terminal_checkpoint_id"], self.final_id)
        self.assertEqual(proof["flops"], (self.rollout + self.policy) * self.SAVE_EVERY // self.STEPS)
        self.assertGreater(sum(proof["remaining_budget_tokens"].values()), 0)
        chosen = proof["trajectory_credit"]["domains"]
        terminal = self.verify()["trajectory_credit"]["domains"]
        for domain in ("math", "code"):
            self.assertEqual(chosen[domain]["updates"], terminal[domain]["updates"] - (domain == self.terminal_domain))
            self.assertEqual(chosen[domain]["positive_lr_updates"], terminal[domain]["positive_lr_updates"])
        self.assertLess(chosen[self.terminal_domain]["nonzero_credit_targets"], terminal[self.terminal_domain]["nonzero_credit_targets"])
        self.change_rank(lambda rows: rows.__delitem__(-2))
        with self.assertRaisesRegex(ValueError, "stock RL save boundary"):
            self.release_proof(self.SAVE_EVERY)

    def test_stock_metadata_is_never_full_stream_evidence(self):
        args = NS(command="rl-accounting", run_id=self.launch["run_id"], checkpoint=self.final_model,
                  metadata=self.final_meta_path, manifest=None, manifest_sha256=None, parent_checkpoint=None,
                  parent_metadata=None, estimator=None)
        receipt = accounting._audit(args)
        self.assertEqual((receipt["status"], receipt["full_stream"]), ("partial", "not_observed"))
        self.assertIsNone(receipt["padded_positions"])
        self.assertIsNone(receipt["independent_flops"])
        self.assertEqual(self.credit_probe(receipt)["trajectory_credit"], "not_observed")

    def test_wrong_parent_id_metadata_or_ledger_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "parent checkpoint/metadata bind"):
            self.verify(parent_checkpoint_id="rl:other:40")
        with self.assertRaisesRegex(ValueError, "parent checkpoint/metadata bind"):
            self.verify(parent_metadata_sha256="5" * 64)
        alternate = deepcopy(self.parent_meta)
        alternate["compute_ledger"]["stages"][0]["uid"] = "e" * 32
        with self.assertRaisesRegex(ValueError, "ledger ancestry"):
            self.verify(parent_metadata=alternate)
        with self.assertRaisesRegex(ValueError, "selected checkpoint/metadata bind"):
            self.verify(metadata_sha256="7" * 64)

    def test_missing_start_boundary_is_rejected(self):
        self.change_rank(lambda rows: rows.pop(0))
        with self.assertRaisesRegex(ValueError, "start/rank/geometry"):
            self.verify()

    def test_missing_rank_is_rejected(self):
        accounting._rank_path(self.traces, 1).unlink()
        with self.assertRaisesRegex(ValueError, "missing or unexpected RL rank"):
            self.verify()

    def test_domain_after_probe_limit_has_to_match_stock_schedule(self):
        def switch_domain(rows):
            rows[33][1] = "code" if rows[33][1] == "math" else "math"

        self.change_rank(switch_domain)
        with self.assertRaisesRegex(ValueError, "step/rank/domain sequence mismatch at step 33"):
            self.verify()

    def test_missing_step_after_probe_limit(self):
        self.change_rank(lambda rows: rows.pop(33))
        with self.assertRaisesRegex(ValueError, "step/rank/domain sequence mismatch at step 33"):
            self.verify()

    def test_duplicate_step_after_probe_limit(self):
        self.change_rank(lambda rows: rows.insert(34, rows[33]))
        with self.assertRaisesRegex(ValueError, "step/rank/domain sequence mismatch at step 34"):
            self.verify()

    def test_duplicate_or_missing_completion_is_rejected(self):
        self.change_rank(lambda rows: rows.append(rows[-1]))
        with self.assertRaisesRegex(ValueError, "completion boundary"):
            self.verify()
        self.change_rank(lambda rows: rows.__delitem__(slice(-2, None)), reseal=False)
        with self.assertRaisesRegex(ValueError, "missing, truncated"):
            self.verify()

    def test_resealed_wrong_problem_shard_is_rejected(self):
        self.change_rank(lambda rows: rows[33][2].reverse())
        with self.assertRaisesRegex(ValueError, "actual pre-shard batch"):
            self.verify()

    def test_wrong_decode_geometry_is_rejected_even_after_reseal(self):
        self.change_rank(lambda rows: rows[33][5].__setitem__(0, rows[33][5][0] + 1))
        with self.assertRaisesRegex(ValueError, "row lengths disagree with decode duration"):
            self.verify()

    def test_wrong_policy_padding_and_unpadded_debit_are_independently_rejected(self):
        self.change_rank(lambda rows: rows[33][7].__setitem__(0, rows[33][7][0] + 32))
        with self.assertRaisesRegex(ValueError, "padded policy positions"):
            self.verify()
        self.change_rank(lambda rows: (rows[33][7].__setitem__(0, rows[33][7][0] - 32),
                                      rows[33].__setitem__(8, rows[33][8] + 1)))
        with self.assertRaisesRegex(ValueError, "unpadded rank token debit"):
            self.verify()

    def test_resealed_rank_credit_must_match_masks_and_centered_advantages(self):
        self.change_rank(lambda rows: rows[33][11].__setitem__(2, 1))
        with self.assertRaisesRegex(ValueError, "shifted policy target count"):
            self.verify()
        self.change_rank(lambda rows: (rows[33][11].__setitem__(2, sum(rows[33][11][0])),
                                      rows[33][11][1].__setitem__(0, 1)))
        with self.assertRaisesRegex(ValueError, "not centered binary rewards"):
            self.verify()

    def test_optimizer_rates_must_match_every_rank_and_post_debit_schedule(self):
        def wrong_rates(rows):
            rows[33][11][3][0][1] = 0

        self.change_rank(wrong_rates)
        with self.assertRaisesRegex(ValueError, "rates disagree across ranks"):
            self.verify()
        self.change_rank(wrong_rates, rank=1)
        with self.assertRaisesRegex(ValueError, "rate differs from the fixed post-debit schedule"):
            self.verify()

    def test_wrong_digest_or_source_revision_cannot_be_accepted(self):
        with self.assertRaisesRegex(ValueError, "source revision or observer provenance"):
            self.verify(source_revision="0" * 40)
        manifest = json.loads(self.manifest.read_bytes())
        manifest["origin"]["course_sources"]["nanochat/engine.py"] = "0" * 64
        self.manifest.write_bytes(accounting._encode(manifest))
        with self.assertRaisesRegex(ValueError, "source revision or observer provenance"):
            self.verify()
        self.reseal()
        rank = accounting._rank_path(self.traces, 0)
        rank.write_bytes(rank.read_bytes().replace(b"[33,", b"[ 33,", 1))
        with self.assertRaisesRegex(ValueError, "rank stream digest mismatch"):
            self.verify()

    def test_bad_manifest_pin_precedes_decoding_and_rank_io(self):
        bad_pin = "0" * 64
        with (patch.object(accounting, "_json", side_effect=AssertionError("decoded before checking manifest pin")),
              patch.object(accounting, "_rank_path", side_effect=AssertionError("looked for rank streams")),
              self.assertRaisesRegex(ValueError, "RL manifest SHA-256 pin mismatch")):
            self.verify(manifest_sha256=bad_pin)

    def test_committed_observer_stays_verifiable_across_revisions(self):
        root = self.base / "history"
        root.mkdir()

        def git(*args):
            return subprocess.check_output(
                ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", *args], cwd=root,
            ).decode().strip()

        git("init", "-q")
        paths = (*accounting.COURSE_FILES, *accounting.PROJECT_FILES, accounting.EDITABLE_MODEL, accounting.OBSERVER)
        for name in paths:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((accounting.ROOT / name).read_bytes())
            git("update-index", "--add", "--cacheinfo", f"100644,{git('hash-object', '-w', name)},{name}")
        old = git("commit-tree", git("write-tree"), "-m", "Historical observer")
        observer = root / accounting.OBSERVER
        old_digest = accounting.sha256_file(observer)
        self.launch["source_revision"] = old
        self.traces = self.base / "historical-capture"
        self.traces.mkdir()
        with patch.object(accounting, "ROOT", root), patch.object(accounting, "__file__", str(observer)):
            git("update-ref", "HEAD", old)
            with patch.object(accounting, "source_revision", side_effect=lambda: git("rev-parse", "HEAD")):
                self.populate_trace(capture=True)
                self.assertEqual(self.origin["observer_sha256"], old_digest)
                observer.write_bytes(observer.read_bytes() + b"\n# different verifier revision\n")
                with self.assertRaisesRegex(ValueError, "dirty observer is unconfirmed"):
                    accounting._origin(self.launch, capture=True)
                git("update-index", accounting.OBSERVER)
                newer = git("commit-tree", git("write-tree"), "-p", old, "-m", "Different observer bytes")
                git("update-ref", "HEAD", newer)
                self.assertNotEqual(accounting.sha256_file(observer), old_digest)
                self.assertEqual(self.verify()["steps"], self.STEPS)

                manifest = json.loads(self.manifest.read_bytes())
                manifest["origin"]["observer_sha256"] = accounting.sha256_file(observer)
                self.manifest.write_bytes(accounting._encode(manifest))
                with self.assertRaisesRegex(ValueError, "observer provenance mismatch at launch revision"):
                    self.verify()

    def test_stable_project_revision_cannot_redefine_protected_rl_source(self):
        paths = (*accounting.COURSE_FILES, *accounting.PROJECT_FILES, accounting.EDITABLE_MODEL)
        project = self.base / "modified-project"
        committed = {}
        edited = "scripts/chat_rl.py"
        for name in paths:
            target = project / name
            target.parent.mkdir(parents=True, exist_ok=True)
            contents = (accounting.ROOT / name).read_bytes()
            target.write_bytes(contents + b"\n# unauthorized stable edit\n" if name == edited else contents)
            committed[name] = accounting.sha256_file(target)
        # The edited file matches its project commit but still fails the course pin.
        with patch.object(accounting, "ROOT", project), patch.object(accounting, "_committed_sources", return_value=committed):
            with self.assertRaisesRegex(ValueError, "scripts/chat_rl.py"):
                accounting._origin(self.launch, capture=True)
            (project / edited).write_bytes(accounting.STOCK.read_bytes())
            with self.assertRaisesRegex(ValueError, "recorded RL project revision modifies protected course source"):
                accounting._origin(self.launch)

    def test_model_identity_is_not_a_course_file_requirement(self):
        committed = dict(accounting._committed_sources(accounting.ROOT, self.launch["source_revision"]))
        committed[accounting.EDITABLE_MODEL] = "9" * 64
        with patch.object(accounting, "_committed_sources", return_value=committed):
            core = accounting._origin(self.launch)
        self.assertEqual(core["editable_model_sha256"], "9" * 64)
        self.assertNotIn(accounting.EDITABLE_MODEL, core["course_sources"])

    def test_budget_overshoot_uses_inherited_ledger_not_just_rl_stage(self):
        parent = deepcopy(self.parent_meta)
        selected = parent["compute_ledger"]["stages"]
        selected[0]["flops"] = float(accounting.CAP - 1024)
        selected[1]["flops"] = 1.0
        selected[2]["flops"] = 501.0
        parent["compute_ledger"]["train_flops"] = (selected[0]["flops"] + 1.0) + 501.0
        terminal = deepcopy(self.final_meta)
        terminal["compute_ledger"]["stages"] = [*selected, self.stage]
        terminal["compute_ledger"]["train_flops"] = parent["compute_ledger"]["train_flops"] + self.stage["flops"]
        with self.assertRaisesRegex(ValueError, "preflight inherited ledger"):
            self.verify(parent_metadata=parent, metadata=terminal)

    def test_base_parent_uses_stock_metadata_stage_and_directory(self):
        ledger = self.parent_meta["compute_ledger"]
        ledger["stages"], ledger["train_flops"] = ledger["stages"][:1], ledger["stages"][0]["flops"]
        self.assertEqual(accounting._ledger(self.parent_meta, "base:base:5")[0], ledger)
        self.assertEqual(accounting._paths(self.base, "base:base:5")[0],
                         self.base / "base_checkpoints/base/model_000005.pt")

    def test_live_authorization_is_checked_before_opening_any_input(self):
        with self.assertRaisesRegex(ValueError, "explicit --execute"):
            accounting._capture(NS(execute=False, isolated_offline=True))
        with self.assertRaisesRegex(ValueError, "--isolated-offline"):
            accounting._capture(NS(execute=True, isolated_offline=False))

    def test_over_cap_preflight_stops_before_cache_or_weight_access(self):
        proof = deepcopy(self.preflight)
        proof["inherited_flops"] = accounting.CAP - 1024
        proof["bound"] = accounting._upper_bound(self.launch, self.extrema, self.model, proof["inherited_flops"])
        self.preflight_path.write_bytes(accounting._encode(proof))
        args = NS(execute=True, isolated_offline=True, launch=self.launch_path, run_id=self.launch["run_id"],
                  preflight=self.preflight_path, preflight_sha256=accounting.sha256_file(self.preflight_path))
        with (patch.object(accounting, "_origin", return_value=self.core),
              patch.object(accounting, "_base_dir", side_effect=AssertionError("cache must not be accessed")),
              self.assertRaisesRegex(ValueError, "conservative RL preflight bound exceeds")):
            accounting._capture(args)

    def test_reservation_is_exclusive_and_preserves_existing_checkpoint(self):
        candidate = self.base / "fresh-tag"
        traces = self.base / "fresh-traces"
        accounting._reserve_output(candidate, traces, self.origin)
        original = candidate / "model_000001.pt"
        original.write_bytes(b"original")
        second = self.base / "competing-traces"
        with self.assertRaises(FileExistsError):
            accounting._reserve_output(candidate, second, self.origin)
        self.assertEqual(original.read_bytes(), b"original")
        self.assertFalse(second.exists())

    def test_network_backed_logging_is_not_a_capture_option(self):
        with self.assertRaisesRegex(ValueError, "stock dummy logging"):
            accounting._launch(self.launch | {"stock_run": "wandb"})

    def test_default_budget_mode_does_not_mutate_launch_and_rejects_realized_cap_fields(self):
        original = deepcopy(self.launch)
        returned = accounting._launch(original)
        self.assertEqual(original, self.launch)
        self.assertEqual(returned, self.launch)
        self.assertNotIn("budget_mode", original)
        self.assertNotIn("realized_cap_flops", original)
        self.assertEqual(accounting._budget_mode(original), ("upper_bound", None))

        for bad_mode in ("bogus", "", None, 123, True):
            with self.subTest(bad_mode=bad_mode), self.assertRaisesRegex(ValueError, "invalid RL budget_mode"):
                accounting._launch(self.launch | {"budget_mode": bad_mode})

        for bad_launch in (
            self.launch | {"realized_cap_flops": accounting.CAP},
            self.launch | {"realized_cap_flops": None},
            self.launch | {"budget_mode": "upper_bound", "realized_cap_flops": accounting.CAP},
        ):
            with self.subTest(bad_launch=bad_launch), self.assertRaisesRegex(ValueError, "only allowed when budget_mode is realized_cap"):
                accounting._launch(bad_launch)

        for bad_cap in (0, -1, True, False, float(accounting.CAP), accounting.CAP + 1, "3000000000000000000"):
            with self.subTest(bad_cap=bad_cap), self.assertRaisesRegex(ValueError, "invalid RL realized_cap_flops"):
                accounting._launch(self.launch | {"budget_mode": "realized_cap", "realized_cap_flops": bad_cap})

        for bad_budget in ({"math": 100.0, "code": 0}, {"math": 100, "code": 50.5}):
            with self.subTest(bad_budget=bad_budget), self.assertRaisesRegex(ValueError, "budgets must be integers"):
                accounting._launch(self.launch | {"budget_mode": "realized_cap", "budget": bad_budget,
                                                  "data_fingerprints": {"gsm8k": "1" * 64} if bad_budget["code"] == 0 else self.data})

        # Omitted realized_cap_flops under realized_cap defaults to CAP without mutating launch
        rc_launch = deepcopy(self.launch | {"budget_mode": "realized_cap"})
        rc_snapshot = deepcopy(rc_launch)
        accounting._launch(rc_launch)
        self.assertEqual(rc_launch, rc_snapshot)
        self.assertNotIn("realized_cap_flops", rc_launch)
        self.assertEqual(accounting._budget_mode(rc_launch), ("realized_cap", accounting.CAP))

    def test_realized_cap_preflight_exact_1p75x_accept_and_reject(self):
        import math as pymath
        from fractions import Fraction

        # Exact 1.75x F arithmetic on synthetic model
        total_tokens = self.budget["math"] + self.budget["code"]
        expected_est_rl = pymath.ceil(Fraction(total_tokens * self.UNIT * 175, 100))
        # Make inherited huge so upper_bound > CAP while exact 1.75x fits realized_cap_flops!
        bound_test = accounting._upper_bound(self.launch, self.extrema, self.model, 0)
        self.assertGreater(bound_test["upper_lineage_flops"], expected_est_rl)
        inherited = accounting.CAP - expected_est_rl - 10_000
        exact_cap = inherited + expected_est_rl  # fits by 0 FLOPs!
        self.assertLess(exact_cap, accounting.CAP)
        self.assertGreater(inherited + bound_test["upper_lineage_flops"], accounting.CAP)

        rc_launch = self.launch | {"budget_mode": "realized_cap", "realized_cap_flops": exact_cap}
        accounting._origin(rc_launch)
        rc_launch_path = self.base / "rc_launch.json"
        rc_launch_path.write_bytes(accounting._encode(rc_launch))

        facts = {"extrema": self.extrema, "tokenizer_vocab_size": 32768}
        model_with_vocab = deepcopy(self.model)
        model_with_vocab["config"] = self.CONFIG | {"vocab_size": 32768}
        args = NS(command="rl-accounting-preflight", run_id=rc_launch["run_id"], launch=rc_launch_path,
                  extrema=None, extrema_sha256=None)

        def run_preflight(launch_obj, inh):
            core_obj = accounting._origin(launch_obj)
            rc_launch_path.write_bytes(accounting._encode(launch_obj))
            with patch.object(accounting, "_origin", return_value=core_obj), \
                    patch.object(accounting, "_base_dir", return_value=self.base), \
                    patch.object(accounting, "_read_parent", return_value=({}, {"train_flops": inh})), \
                    patch.object(accounting, "_meta_graph", return_value=model_with_vocab), \
                    patch.object(accounting, "_preflight_extrema", return_value=facts):
                return core_obj, accounting._preflight(args)

        core_ok, pf_ok = run_preflight(rc_launch, inherited)
        self.assertEqual(pf_ok["status"], "ok")
        self.assertEqual(pf_ok["budget_mode"], "realized_cap")
        self.assertEqual(pf_ok["realized_cap_flops"], exact_cap)
        self.assertEqual(pf_ok["realized_preflight"], {
            "multiplier": "1.75",
            "estimated_rl_flops": expected_est_rl,
            "estimated_lineage_flops": exact_cap,
            "cap_limit_flops": exact_cap,
            "fits": True,
        })
        self.assertGreater(pf_ok["bound"]["upper_lineage_flops"], accounting.CAP)
        checked = accounting._check_preflight(core_ok, pf_ok)
        self.assertEqual(checked, pf_ok["bound"])

        # 1 FLOP tighter cap -> preflight returns status="failed" and _check_preflight rejects!
        rc_launch_tight = self.launch | {"budget_mode": "realized_cap", "realized_cap_flops": exact_cap - 1}
        core_fail, pf_fail = run_preflight(rc_launch_tight, inherited)
        self.assertEqual(pf_fail["status"], "failed")
        self.assertFalse(pf_fail["realized_preflight"]["fits"])
        with self.assertRaisesRegex(ValueError, "missing compliant preflight"):
            accounting._check_preflight(core_fail, pf_fail)
        # Forging status="ok" or fits=True still fails closed!
        forged = deepcopy(pf_fail)
        forged["status"] = "ok"
        forged["realized_preflight"]["fits"] = True
        with self.assertRaisesRegex(ValueError, "realized_cap RL preflight exceeds cap limit or is inconsistent"):
            accounting._check_preflight(core_fail, forged)

        # Unexpected realized_cap fields under default upper_bound preflight fail closed
        forged_ub = deepcopy(self.preflight)
        forged_ub["realized_preflight"] = pf_ok["realized_preflight"]
        with self.assertRaisesRegex(ValueError, "unexpected realized_cap preflight fields"):
            accounting._check_preflight(self.core, forged_ub)

    def test_realized_cap_verify_lineage_and_release_compute_proof(self):
        # Set up a full realized_cap capture where upper_lineage_flops > CAP,
        # exact 1.75x preflight fits realized_cap_flops, and realized terminal_lineage_flops <= realized_cap_flops.
        import math as pymath
        from fractions import Fraction

        total_tokens = self.budget["math"] + self.budget["code"]
        est_1p75 = pymath.ceil(Fraction(total_tokens * self.UNIT * 175, 100))
        realized_rl = self.rollout + self.policy
        self.assertLessEqual(realized_rl, est_1p75)

        # Raise inherited parent flops so upper_bound > CAP while realized_cap fits cleanly
        parent_big = deepcopy(self.parent_meta)
        # Choose stage FLOPs cleanly representable in binary64 (multiples of 2**10 at ~3e18 scale)
        inherited_base = ((accounting.CAP - est_1p75 - 10_000_000) // 1024) * 1024
        s0 = float(inherited_base)
        s1 = float(1024 * 16)
        s2 = float(1024 * 8)
        parent_big["compute_ledger"]["stages"][0]["flops"] = s0
        parent_big["compute_ledger"]["stages"][1]["flops"] = s1
        parent_big["compute_ledger"]["stages"][2]["flops"] = s2
        parent_big["compute_ledger"]["train_flops"] = (s0 + s1) + s2
        inherited_big = int(parent_big["compute_ledger"]["train_flops"])
        self.assertEqual(float(inherited_big), parent_big["compute_ledger"]["train_flops"])
        self.parent_meta = parent_big
        self.parent_meta_path.write_bytes(accounting._encode(self.parent_meta))

        cap_limit = inherited_big + est_1p75 + 1_000_000
        self.assertLess(cap_limit, accounting.CAP)

        self.launch = {
            **self.launch,
            "parent_metadata_sha256": accounting.sha256_file(self.parent_meta_path),
            "budget_mode": "realized_cap",
            "realized_cap_flops": cap_limit,
        }
        self.traces = self.base / "capture_realized_cap"
        self.traces.mkdir()
        self.core = accounting._origin(self.launch)
        bound = accounting._upper_bound(self.launch, self.extrema, self.model, inherited_big)
        self.assertGreater(bound["upper_lineage_flops"], accounting.CAP)
        rpf = accounting._realized_preflight(self.launch, self.model, inherited_big, cap_limit)
        self.assertTrue(rpf["fits"])

        self.preflight = {
            "schema_version": 1, "tool": "rl-accounting-preflight", "status": "ok", "scope": accounting.PREFLIGHT_SCOPE,
            "run_id": self.launch["run_id"], "launch_sha256": accounting._sha(accounting._encode(self.core)),
            "source_revision": self.launch["source_revision"], "course_revision": self.core["course_revision"],
            "editable_model_sha256": self.core["editable_model_sha256"],
            "extrema": self.extrema, "model": self.model, "inherited_flops": inherited_big,
            "bound": bound, "budget_mode": "realized_cap", "realized_cap_flops": cap_limit,
            "realized_preflight": rpf,
        }
        self.launch_path.write_bytes(accounting._encode(self.launch))
        self.preflight_path.write_bytes(accounting._encode(self.preflight))
        self.origin = accounting._capture_origin(self.core, self.preflight, accounting.sha256_file(self.preflight_path))
        (self.traces / "origin.json").write_bytes(accounting._encode(self.origin))
        self.capture()
        self.reseal()

        # 1. verify_lineage accepts when terminal_lineage_flops <= realized_cap_flops <= CAP
        proof = self.verify()
        self.assertEqual(proof["status"], "ok")
        self.assertEqual(proof["budget_mode"], "realized_cap")
        self.assertEqual(proof["realized_cap_flops"], cap_limit)
        self.assertLessEqual(proof["lineage_flops_using_inherited_ledger"], cap_limit)

        # 2. release._compute_proof reconciles cleanly under realized_cap mode!
        rel_proof = self.release_proof(self.STEPS)
        self.assertEqual(rel_proof["status"], "ok")
        self.assertEqual(rel_proof["flops"], self.rollout + self.policy)

        # 3. Fail-closed reject when terminal_lineage_flops > realized_cap_flops (even if < CAP!)
        # Construct a tighter cap_limit that still passes 1.75x? Wait: realized_rl < est_1p75 normally,
        # so simulate a realized overshoot above cap_limit by patching _realized_preflight or setting
        # realized_cap_flops between est_1p75 (with small est) and terminal_lineage_flops.
        # Specifically: verify_lineage checks terminal_lineage_flops <= cap_limit even if preflight passed!
        terminal_flops = inherited_big + self.rollout + self.policy
        tighter_cap = terminal_flops - 1
        self.assertLess(tighter_cap, accounting.CAP)
        tight_launch = self.launch | {"realized_cap_flops": tighter_cap}
        tight_core = accounting._origin(tight_launch)
        fake_rpf = {
            "multiplier": "1.75", "estimated_rl_flops": 1, "estimated_lineage_flops": inherited_big + 1,
            "cap_limit_flops": tighter_cap, "fits": True,
        }
        tight_pf = deepcopy(self.preflight) | {
            "launch_sha256": accounting._sha(accounting._encode(tight_core)),
            "realized_cap_flops": tighter_cap,
            "realized_preflight": fake_rpf,
        }
        tight_pf_path = self.base / "tight_pf.json"
        tight_pf_path.write_bytes(accounting._encode(tight_pf))
        tight_launch_path = self.base / "tight_launch.json"
        tight_launch_path.write_bytes(accounting._encode(tight_launch))
        tight_traces = self.base / "capture_tight"
        tight_traces.mkdir()
        with patch.object(accounting, "_realized_preflight", return_value=fake_rpf):
            self.launch = tight_launch
            self.launch_path = tight_launch_path
            self.preflight = tight_pf
            self.preflight_path = tight_pf_path
            self.core = tight_core
            self.traces = tight_traces
            self.origin = accounting._capture_origin(self.core, self.preflight, accounting.sha256_file(self.preflight_path))
            (self.traces / "origin.json").write_bytes(accounting._encode(self.origin))
            self.capture()
            self.reseal()
            with self.assertRaisesRegex(ValueError, "exceeds realized_cap limit"):
                self.verify()

        # 4. Also fail closed when realized_cap_flops == CAP (omitted) and terminal_lineage_flops > CAP
        over_cap_parent = deepcopy(self.parent_meta)
        over_base = ((accounting.CAP - self.rollout - self.policy + 10_000_000) // 1024) * 1024
        # Ensure over_base < CAP so inherited < CAP, while inherited + realized_rl > CAP
        over_base = min(over_base, ((accounting.CAP - 1024 * 64) // 1024) * 1024)
        self.assertGreater(over_base + self.rollout + self.policy, accounting.CAP)
        s0_o, s1_o, s2_o = float(over_base - 1024 * 24), float(1024 * 16), float(1024 * 8)
        over_cap_parent["compute_ledger"]["stages"][0]["flops"] = s0_o
        over_cap_parent["compute_ledger"]["stages"][1]["flops"] = s1_o
        over_cap_parent["compute_ledger"]["stages"][2]["flops"] = s2_o
        over_cap_parent["compute_ledger"]["train_flops"] = (s0_o + s1_o) + s2_o
        over_inh = int(over_cap_parent["compute_ledger"]["train_flops"])
        self.assertLess(over_inh, accounting.CAP)
        self.assertGreater(over_inh + self.rollout + self.policy, accounting.CAP)
        self.parent_meta = over_cap_parent
        self.parent_meta_path.write_bytes(accounting._encode(self.parent_meta))
        over_launch = {k: v for k, v in self.launch.items() if k != "realized_cap_flops"} | {
            "parent_metadata_sha256": accounting.sha256_file(self.parent_meta_path),
            "budget_mode": "realized_cap",
        }
        over_core = accounting._origin(over_launch)
        over_bound = accounting._upper_bound(over_launch, self.extrema, self.model, over_inh)
        fake_rpf_cap = {
            "multiplier": "1.75", "estimated_rl_flops": 1, "estimated_lineage_flops": over_inh + 1,
            "cap_limit_flops": accounting.CAP, "fits": True,
        }
        over_pf = deepcopy(self.preflight) | {
            "launch_sha256": accounting._sha(accounting._encode(over_core)),
            "inherited_flops": over_inh,
            "bound": over_bound,
            "realized_cap_flops": accounting.CAP,
            "realized_preflight": fake_rpf_cap,
        }
        over_pf_path = self.base / "over_pf.json"
        over_pf_path.write_bytes(accounting._encode(over_pf))
        over_launch_path = self.base / "over_launch.json"
        over_launch_path.write_bytes(accounting._encode(over_launch))
        over_traces = self.base / "capture_over_cap"
        over_traces.mkdir()
        with patch.object(accounting, "_realized_preflight", return_value=fake_rpf_cap):
            self.launch = over_launch
            self.launch_path = over_launch_path
            self.preflight = over_pf
            self.preflight_path = over_pf_path
            self.core = over_core
            self.traces = over_traces
            self.origin = accounting._capture_origin(self.core, self.preflight, accounting.sha256_file(self.preflight_path))
            (self.traces / "origin.json").write_bytes(accounting._encode(self.origin))
            self.capture()
            self.reseal()
            with self.assertRaisesRegex(ValueError, "exceeds realized_cap limit"):
                self.verify()


class DevelopmentRLQualificationTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.launch = {"schema_version": 1, "run_id": "mini-C0-rl", "source_revision": "a" * 40,
                       "parent_checkpoint_id": "sft:mini-C0-sft:6", "parent_metadata_sha256": "1" * 64,
                       "tokenizer_sha256": "2" * 64, "output_tag": "mini-C0-rl", "world_size": 1,
                       "device_type": "cuda", "budget": {"math": 1_000_000, "code": 1_000_000},
                       "data_fingerprints": {name: "3" * 64 for name in ("gsm8k", "tinygsm", "mbpp")}}
        self.core = {"launch": self.launch, "course_revision": "b" * 40, "editable_model_sha256": "4" * 64}
        model = {"official_matmul_parameters": 1_000_000, "windows_left_distance": [1024] * 6,
                 "config": {"vocab_size": 32768, "n_layer": 6, "n_embd": 384, "n_head": 3,
                            "n_kv_head": 3, "sequence_len": 1024}}
        self.extrema = {"gsm8k": {"rows": 40, "min_prompt": 70, "max_prompt": 768},
                        "tinygsm": {"rows": 40, "min_prompt": 80, "max_prompt": 600},
                        "mbpp": {"rows": 40, "min_prompt": 90, "max_prompt": 769}}
        self.launch_pin = accounting._sha(accounting._encode(self.core))
        self.proof = {"schema_version": 1, "tool": "rl-accounting-preflight", "status": "ok",
                      "scope": accounting.PREFLIGHT_SCOPE, "run_id": self.launch["run_id"],
                      "launch_sha256": self.launch_pin, "source_revision": self.launch["source_revision"],
                      "course_revision": self.core["course_revision"],
                      "editable_model_sha256": self.core["editable_model_sha256"], "extrema": self.extrema,
                      "model": model, "inherited_flops": 1_000,
                      "bound": accounting._upper_bound(self.launch, self.extrema, model, 1_000),
                      "prompt_handoff": accounting.PROMPT_HANDOFF_SCOPE,
                      "input_identities": {name: {"train.jsonl": [1, i, 20, 3, 4]}
                                           for i, name in enumerate(self.extrema, 1)}}
        self.launch_file, self.preflight_file, self.receipt_file = (self.base / name for name in
                                                                 ("launch.json", "preflight.json", "receipt.json"))
        self.write(self.launch_file, self.launch)
        self.preflight_pin = self.write(self.preflight_file, self.proof)

    @staticmethod
    def write(path, data):
        raw = accounting._encode(data)
        path.write_bytes(raw)
        return accounting._sha(raw)

    def receipt(self, backend="sdpa"):
        workload = accounting._runtime_workload(self.launch, self.proof)
        runtime = {"layout": {"backend": "FA3" if backend == "fa3" else "PyTorch SDPA",
                              "world_size": 1, "dtype": "torch.bfloat16", "device_type": "cuda",
                              "batch_size": 256, "device": "Synthetic A100", "torch_version": "2.9.1"},
                   "device_uuid": "GPU-test", "capability": [8, 0], "total_memory": 40 << 30, "cuda_version": "12.8",
                   "fa3_kernel_sha256": "5" * 64 if backend == "fa3" else None}
        return {"schema_version": 1, "tool": "rl-accounting-qualify", "status": "ok",
                "scope": accounting.QUALIFICATION_SCOPE, "run_id": self.launch["run_id"],
                "launch_sha256": self.launch_pin, "source_revision": self.launch["source_revision"],
                "preflight_sha256": self.preflight_pin, "attention_backend": backend, "workload": workload,
                "runtime": runtime, "parent_file_identity": [1, 2, 500, 3, 4], "resident_optimizer_state_bytes": 300,
                "rollout": {"observed": accounting._rollout_expected(workload), "seconds": 1,
                            "peak_allocated_bytes": 3 << 30, "peak_reserved_bytes": 3 << 30},
                "policy": {"observed": accounting._policy_expected(workload), "seconds": 1,
                           "peak_allocated_bytes": 5 << 30, "peak_reserved_bytes": 5 << 30}}

    def verify(self, pin, **kwargs):
        with patch.object(accounting, "_origin", return_value=self.core):
            return accounting.validate_runtime_qualification(
                self.receipt_file, receipt_sha256=pin, launch_path=self.launch_file,
                preflight_path=self.preflight_file, preflight_sha256=self.preflight_pin,
                **({"attention_backend": "sdpa"} | kwargs))

    def test_engine_final_forward_and_shifted_policy_use_different_context_boundaries(self):
        for prompt, rollout_fits, policy_fits in [(768, True, True), (769, False, True), (770, False, False)]:
            with self.subTest(prompt=prompt):
                self.extrema["mbpp"]["max_prompt"] = prompt
                shape = accounting._runtime_workload(self.launch, self.proof)
                self.assertEqual(shape["rollout_rows"], 16 * 16)
                self.assertEqual(shape["policy_rows"], 32)
                self.assertEqual(shape["max_prompt_by_domain"], {"math": 768, "code": prompt})
                self.assertEqual(shape["short_prompt"], prompt - 1)
                self.assertEqual(shape["ragged_cache_shape"], [6, 256, prompt + 257, 3, 128])
                self.assertEqual(shape["ragged_kv_bytes"], 2 * 6 * 256 * (prompt + 257) * 3 * 128 * 2)
                self.assertEqual(shape["final_decode_position"], prompt + 255)
                self.assertEqual(shape["policy_positions"], prompt + 255)
                self.assertEqual(shape["policy_fp32_logits_bytes"], 32 * (prompt + 255) * 32768 * 4)
                self.assertEqual(shape["rollout_within_nominal_context"], rollout_fits)
                self.assertEqual(shape["policy_within_nominal_context"], policy_fits)
                self.assertEqual(shape["max_terminal_debit_tokens"]["code"], 999_999 + 256 * (prompt + 256))

    def test_receipt_binds_preflight_workload_and_observed_layout(self):
        proof = self.receipt()
        pin = self.write(self.receipt_file, proof)
        self.assertEqual(self.verify(pin, observed_layout=proof["runtime"]["layout"]), proof)
        qualified = accounting._capture_origin(self.core, self.proof, self.preflight_pin, proof, pin)
        self.assertEqual(qualified["runtime_qualification_sha256"], pin)
        self.assertEqual(qualified["runtime_qualification"], proof)
        canonical = accounting._capture_origin(self.core, self.proof, self.preflight_pin)
        self.assertNotIn("runtime_qualification_sha256", canonical)
        self.assertEqual({k: qualified[k] for k in canonical}, canonical)
        with self.assertRaisesRegex(ValueError, "backend, dtype, kernel or hardware"):
            self.verify(pin, observed_layout=proof["runtime"]["layout"] | {"device": "another GPU"})
        with self.assertRaisesRegex(ValueError, "SHA-256 pin mismatch"):
            self.verify("0" * 64)
        self.write(self.preflight_file, self.proof | {"prompt_handoff": "other"})
        with self.assertRaisesRegex(ValueError, "SHA-256 pin mismatch"):
            self.verify(pin)

    def test_native_fa3_requires_expected_backend_and_fingerprint(self):
        proof = self.receipt("fa3")
        pin = self.write(self.receipt_file, proof)
        self.assertEqual(self.verify(pin, attention_backend="fa3", observed_fa3_kernel_sha256="5" * 64), proof)
        with self.assertRaisesRegex(ValueError, "backend, dtype, kernel or hardware"):
            self.verify(pin)
        with self.assertRaisesRegex(ValueError, "backend, dtype, kernel or hardware"):
            self.verify(pin, attention_backend="fa3", observed_fa3_kernel_sha256="6" * 64)

    def test_receipt_rejects_incomplete_probe_even_if_pinned(self):
        for phase, key, changed in (("rollout", "decode_forwards", 255),
                                    ("rollout", "max_final_cache_length", 1024),
                                    ("policy", "shape", [32, 1023]),
                                    ("policy", "batches", 1)):
            with self.subTest(phase=phase, key=key):
                proof = self.receipt()
                proof[phase]["observed"][key] = changed
                with self.assertRaisesRegex(ValueError, f"inconsistent development RL {phase}"):
                    self.verify(self.write(self.receipt_file, proof))

    def test_only_explicit_fixed_both_domain_single_rank_sft_fork_qualifies(self):
        with self.assertRaisesRegex(ValueError, "explicit --execute"):
            accounting._qualify(NS(execute=False))
        for changed in ({"budget": {"math": 1_000_000, "code": 0}}, {"world_size": 2},
                        {"parent_checkpoint_id": "rl:another:1"}, {"device_type": "cpu"}):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "positive budgets in both domains"):
                accounting._runtime_workload(self.launch | changed, self.proof)
        budget = {"math": 1_100_000, "code": 1_400_000}
        workload = accounting._runtime_workload(self.launch | {"budget": budget}, self.proof)
        self.assertEqual(workload["requested_tokens_by_domain"], budget)
        self.assertEqual(workload["max_terminal_debit_tokens"]["code"], 1_399_999 + 256 * (769 + 256))
        with self.assertRaisesRegex(ValueError, "native stock prompt preflight"):
            accounting._runtime_workload(self.launch, self.proof | {"prompt_handoff": None})
        with self.assertRaisesRegex(ValueError, "pinned built RL artifact identities"):
            accounting._runtime_workload(self.launch, self.proof | {"input_identities": {}})

    def test_minimally_checks_preflight_file_identity_without_rehashing_prepared_bytes(self):
        train = self.base / "train.jsonl"
        train.write_text("pinned train content\n")
        outputs = [("tinygsm", [(train, "unused dummy digest")])]
        proof = {"input_identities": {"tinygsm": {train.name: accounting._input_identity(train)}}}
        with patch.object(accounting, "_prepared_outputs", return_value=outputs), \
                patch.object(accounting, "sha256_file", side_effect=AssertionError("unexpected full scan")):
            accounting._check_preflight_inputs(self.base, self.launch, proof)
            train.write_text("different artifact content length\n")
            with self.assertRaisesRegex(ValueError, "changed identity"):
                accounting._check_preflight_inputs(self.base, self.launch, proof)

    def test_shared_extrema_reuse_binds_exact_sources_tokenizer_and_file_identities(self):
        tokenizer = self.base / "tokenizer/tokenizer.pkl"
        tokenizer.parent.mkdir()
        tokenizer.write_bytes(b"pinned tokenizer")
        prepared = []
        for name in self.extrema:
            directory = self.base / "data" / "rl" / name
            directory.mkdir(parents=True)
            train = directory / "train.jsonl"
            train.write_bytes(b"pinned data")
            files = [("train.jsonl", accounting.sha256_file(train))]
            manifest = {"spec": {"registry": name}, "pipeline_version": "1.1"}
            pin_bytes = json.dumps({"spec": manifest["spec"], "version": "1.1", "outputs": files}, sort_keys=True).encode()
            manifest["fingerprint"] = self.launch["data_fingerprints"][name] = accounting._sha(pin_bytes)
            manifest["outputs"] = [{"file": file, "content_sha256": pin} for file, pin in files]
            self.write(directory / "manifest.json", manifest)
            prepared.append(train)
        self.launch["tokenizer_sha256"] = accounting.sha256_file(tokenizer)
        facts = {"extrema": self.extrema, "prompt_handoff": accounting.PROMPT_HANDOFF_SCOPE,
                 "input_identities": {p.parent.name: {p.name: accounting._input_identity(p)} for p in prepared},
                 "tokenizer_file_identity": accounting._input_identity(tokenizer), "tokenizer_vocab_size": 32768,
                 "tiktoken_version": "stub-test"}
        shared = self.base / "shared-extrema.json"

        def scanned(_base, _launch):
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
            return facts

        with patch.object(accounting, "_origin", return_value=self.core), patch.object(accounting, "_base_dir", return_value=self.base), \
                patch.object(accounting, "_render_extrema", side_effect=scanned) as scan, \
                patch.object(accounting, "_read_parent", side_effect=AssertionError("shared extrema must not read a parent")), \
                patch.object(accounting, "_meta_graph", side_effect=AssertionError("shared extrema has no model")):
            receipt = accounting._extrema(NS(command="rl-accounting-extrema", run_id="shared", launch=self.launch_file))
            scan.assert_called_once_with(self.base, self.launch)
        receipt_pin = self.write(shared, receipt)
        args = NS(command="rl-accounting-preflight", run_id=self.launch["run_id"], launch=self.launch_file,
                  extrema=shared, extrema_sha256=receipt_pin)
        path_open = Path.open

        def open_without_payloads(path, *pos, **kwargs):
            if path in prepared or path == tokenizer:
                self.fail(f"reusing shared extrema opened payload: {path}")
            return path_open(path, *pos, **kwargs)

        def preflight(core):
            with patch.object(accounting, "_origin", return_value=core):
                self.write(self.launch_file, core["launch"])
                return accounting._preflight(NS(**(vars(args) | {"run_id": core["launch"]["run_id"]})))

        with patch.object(accounting, "_base_dir", return_value=self.base), \
                patch.object(accounting, "_read_parent", return_value=({}, {"train_flops": 1_000})), \
                patch.object(accounting, "_meta_graph", return_value=self.proof["model"]), \
                patch.object(accounting, "version", return_value="stub-test"), \
                patch.object(accounting, "_render_extrema", side_effect=AssertionError("unexpected row scan")), \
                patch.object(accounting, "sha256_file", side_effect=AssertionError("unexpected payload hash")), \
                patch.object(Path, "open", open_without_payloads):
            first = preflight(self.core)
            other = self.core | {"launch": self.launch | {"run_id": "mini-C1-rl", "parent_checkpoint_id": "sft:mini-C1-sft:6",
                                                          "output_tag": "mini-C1-rl", "parent_metadata_sha256": "6" * 64}}
            second = preflight(other)
            self.assertNotEqual(first["launch_sha256"], second["launch_sha256"])
            self.assertEqual(first["extrema"], second["extrema"])
            self.assertEqual(first["extrema_sha256"], second["extrema_sha256"])
            for drift in (self.core | {"observer_sha256": "8" * 64}, self.core | {"course_revision": "c" * 40},
                          self.core | {"launch": self.launch | {"tokenizer_sha256": "9" * 64}},
                          self.core | {"launch": self.launch | {"data_fingerprints": self.launch["data_fingerprints"] | {"gsm8k": "9" * 64}}}):
                with self.subTest(drift=drift), self.assertRaisesRegex(ValueError, "do not match pinned sources"):
                    preflight(drift)
            args.extrema_sha256 = "0" * 64
            with self.assertRaisesRegex(ValueError, "pin mismatch"):
                preflight(self.core)
            args.extrema_sha256 = receipt_pin
            with patch.object(accounting, "version", return_value="changed"), self.assertRaisesRegex(ValueError, "tokenizer file or renderer runtime changed"):
                preflight(self.core)
        tokenizer.write_bytes(b"changed tokenizer bytes")
        with (patch.object(accounting, "version", return_value="stub-test"),
              patch.object(Path, "open", open_without_payloads),
              self.assertRaisesRegex(ValueError, "tokenizer file or renderer runtime changed")):
            accounting._preflight_extrema(args, self.base, self.core)
        prepared[0].write_bytes(b"changed data bytes")
        with (patch.object(accounting, "version", return_value="stub-test"),
              patch.object(Path, "open", open_without_payloads),
              self.assertRaisesRegex(ValueError, "artifacts changed identity")):
            accounting._preflight_extrema(args, self.base, self.core)
        with self.assertRaisesRegex(ValueError, "must be paired"):
            accounting._preflight_extrema(NS(extrema=shared), self.base, self.core)

    def test_native_extrema_match_stock_problem_and_tokenizer_without_running_tinygsm(self):
        try:
            from tiktoken import Encoding

            from nanochat import rl
            from nanochat.tokenizer import SPECIAL_TOKENS, RustBPETokenizer
        except ModuleNotFoundError as e:
            self.skipTest(f"native benchmark dependencies unavailable: {e}")
        vocab = {name: 256 + i for i, name in enumerate(SPECIAL_TOKENS)}
        encoding = Encoding(name="rl-test-bytes", pat_str=".", mergeable_ranks={bytes([i]): i for i in range(256)},
                            special_tokens=vocab)
        tokenizer = RustBPETokenizer(encoding, "<|bos|>")
        train = self.base / "train.jsonl"
        train.write_bytes(b'{"question":"abc","answer":"never execute"}\n\n'
                          + accounting._encode({"question": "x" * 2050, "answer": "never execute"}) + b"\n")
        tokenizer_path = self.base / "tokenizer/tokenizer.pkl"
        tokenizer_path.parent.mkdir()
        tokenizer_path.write_bytes(b"synthetic tokenizer")
        outputs = [("tinygsm", [(train, accounting.sha256_file(train))])]
        with patch.object(rl, "execute_code", side_effect=AssertionError("TinyGSM must not execute")), \
                patch.object(RustBPETokenizer, "from_directory", return_value=tokenizer), \
                patch.object(accounting, "_check_tokenizer", return_value=tokenizer_path), \
                patch.object(accounting, "_prepared_outputs", return_value=outputs), \
                patch.object(rl, "make_problem", wraps=rl.make_problem) as make_problem:
            facts = accounting._render_extrema(self.base, self.launch)
        self.assertEqual(facts["extrema"], {"tinygsm": {"rows": 2, "min_prompt": 7, "max_prompt": 2049}})
        self.assertEqual(facts["input_identities"], {"tinygsm": {"train.jsonl": accounting._input_identity(train)}})
        self.assertEqual(facts["tokenizer_vocab_size"], len(vocab) + 256)
        self.assertEqual([call.args[:2] for call in make_problem.call_args_list], [("tinygsm", 0), ("tinygsm", 1)])
        short = accounting._stock_conversation({"question": "abc", "answer": "equally unrendered"})
        prefix = [vocab["<|bos|>"], vocab["<|user_start|>"], 97, 98, 99,
                  vocab["<|user_end|>"], vocab["<|assistant_start|>"]]
        self.assertEqual(tokenizer.render_for_completion(short), prefix)
        with (patch.object(rl, "make_problem", return_value={"id": "tinygsm/0",
                          "conversation": accounting._stock_conversation({"question": "changed", "answer": "none"})}),
              self.assertRaisesRegex(ValueError, "does not match preflight rendering")):
            accounting._verify_prompt_handoff("tinygsm", [(0, short, prefix)], tokenizer)

    def test_probe_uses_native_engine_and_forwards_the_last_column_for_all_rows(self):
        try:
            import torch

            from nanochat import engine, rl
        except ModuleNotFoundError as e:
            self.skipTest(f"native benchmark dependencies unavailable: {e}")

        class Model(torch.nn.Module):
            config = NS(n_kv_head=1, n_head=1, n_embd=2, n_layer=1, vocab_size=16)

            def __init__(self):
                super().__init__()
                self.forward_history = []

            def get_device(self):
                return torch.device("cpu")

            def forward(self, ids, *, kv_cache):
                self.forward_history.append((list(ids.shape), kv_cache.cache_seqlens.tolist()))
                kv_cache.advance(ids.size(1))
                return torch.zeros((*ids.shape, self.config.vocab_size))

        model = Model()
        specials = {f"<|{name}|>": i for i, name in enumerate(
            ("assistant_end", "python_start", "python_end", "output_start", "output_end"), start=1)}
        tokenizer = NS(encode_special=specials.__getitem__, get_bos_token_id=lambda: 0)
        workload = {"long_prompt": 4, "short_prompt": 3, "ragged_cache_shape": [1, 4, 8, 1, 2],
                    "rollout_rows": 4, "final_decode_position": 6}
        with patch.multiple(accounting, PROBLEMS=2, SAMPLES=2, MAX_NEW=3), \
                patch.multiple(rl, NUM_SAMPLES=2, MAX_NEW_TOKENS=3), \
                patch.object(engine, "COMPUTE_DTYPE", torch.bfloat16), \
                patch.object(engine, "use_calculator", side_effect=AssertionError("must not execute tool")):
            observed = accounting._probe_rollout(model, tokenizer, workload, ordinary=6, assistant_end=1)
            self.assertEqual(observed, accounting._rollout_expected(workload))
        self.assertEqual(model.forward_history, [([1, 3], [0]), ([1, 4], [0]),
                                                 ([4, 1], [3, 3, 4, 4]), ([4, 1], [4, 4, 5, 5]),
                                                 ([4, 1], [5, 5, 6, 6])])


if __name__ == "__main__":
    unittest.main()
