"""Exercise the observer, writer, and release verifier with synthetic scalars.

The fixtures need no PyTorch, rollouts, optimizer, reward execution, or datasets.
"""

from builtins import open as open_file
from contextlib import ExitStack
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from scripts.diagnostics import decision, probes, release, rl_accounting as accounting


class FullRLAccountingTest(unittest.TestCase):
    CONFIG = {"sequence_len": 24, "n_embd": 8, "n_head": 2, "n_layer": 2}
    WINDOWS = [4, 24]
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
        arguments = dict(source_revision=self.launch["source_revision"], checkpoint_id=self.final_id,
                         metadata_sha256=self.final_pin[1], metadata=self.final_meta,
                         parent_checkpoint_id=self.parent_id,
                         parent_metadata_sha256=self.launch["parent_metadata_sha256"], parent_metadata=self.parent_meta,
                         model=self.model, world_size=self.WORLD)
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
        with patch.object(accounting, "_json", side_effect=AssertionError("decoded before checking manifest pin")), \
             patch.object(accounting, "_rank_path", side_effect=AssertionError("looked for rank streams")):
            with self.assertRaisesRegex(ValueError, "RL manifest SHA-256 pin mismatch"):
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
        with patch.object(accounting, "_origin", return_value=self.core), \
                patch.object(accounting, "_base_dir", side_effect=AssertionError("cache must not be accessed")):
            with self.assertRaisesRegex(ValueError, "conservative RL preflight bound exceeds"):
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


if __name__ == "__main__":
    unittest.main()
