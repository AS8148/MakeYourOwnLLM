import hashlib
import json
import math
import os
import pickle
import unittest
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import tiktoken
import torch

from nanochat.common import COMPUTE_DTYPE
from nanochat.compute import ledger_add_stage, new_ledger
from nanochat.datapipe import content_sha256
from nanochat.dataset import load_mixture, write_parquet_docs
from nanochat.gpt import GPT, GPTConfig
from nanochat.loss_eval import evaluate_bpb
from scripts.data_audit.built import _fingerprint
from scripts.diagnostics import curves
from scripts.diagnostics.decision import sha256
from scripts.diagnostics.runtime import MODEL_TREATMENT_FIELDS


def _json(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return sha256(path)


class CheckpointCurvesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old_threads)

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        self.root, self.cache = root, root / "cache"
        (self.cache / "tokenizer").mkdir(parents=True)
        stack.enter_context(patch.dict(os.environ, NANOCHAT_BASE_DIR=str(self.cache), HF_HUB_OFFLINE="1"))
        for var in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
            os.environ.pop(var, None)
        stack.enter_context(patch.object(curves, "_ROOT", root))
        self.mixture = {"fineweb": 4.0, "catalog_finemath_a": 3.0,
                        "catalog_finemath_missing": 2.0, "catalog_codeparrot_a": 1.0}
        self.fingerprints = {}
        self.built = {}
        docs = {"fineweb": ["aé", "b", "web web"] * 360, "catalog_finemath_a": ["2+2=4", "3", "é"] * 360,
                "catalog_finemath_missing": [], "catalog_codeparrot_a": ["x = 1", "# é", "pass"] * 32}
        for alias, rows in docs.items():
            # Link only the built alias. The fixture declares training pins but supplies no training files.
            alias_dir = root / "built" / alias
            alias_dir.mkdir(parents=True)
            (self.cache / "data").mkdir(exist_ok=True)
            (self.cache / "data" / alias).symlink_to(alias_dir, target_is_directory=True)
            self.built[alias] = alias_dir
            outputs = {"train/part_00000.parquet": "a" * 64}
            if rows:
                path = alias_dir / "val/part_00000.parquet"
                write_parquet_docs(rows, str(path), row_group_size=128)
                outputs["val/part_00000.parquet"] = content_sha256(str(path))
            spec = {"registry": alias}
            self.fingerprints[alias] = _fingerprint(spec, 1, outputs)
            _json(alias_dir / "manifest.json", {"name": alias, "kind": "pretrain", "spec": spec,
                  "pipeline_version": 1, "counts": {"val": len(rows)}, "fingerprint": self.fingerprints[alias],
                  "outputs": [{"file": name, "content_sha256": pin} for name, pin in outputs.items()]})
        ranks = {bytes([i]): i for i in range(256)}
        ranks["é".encode()] = 256
        encoding = tiktoken.Encoding(name="curve-fixture", pat_str=r"(?s:.)", mergeable_ranks=ranks,
                                     special_tokens={"<|bos|>": 257})
        self.tokenizer = self.cache / "tokenizer/tokenizer.pkl"
        self.tokenizer.write_bytes(pickle.dumps(encoding))
        self.map_path = self.cache / "tokenizer/token_bytes.pt"
        self.token_bytes = torch.tensor([1] * 256 + [2, 0])
        torch.save(self.token_bytes, self.map_path)
        self.lock_path = root / "configs/data/focused.lock.json"
        self.lock = {"sources": {"pretrain": self.fingerprints}, "tokenizer_sha256": sha256(self.tokenizer),
                     "token_bytes_sha256": sha256(self.map_path), "pretrain_mixture_sha256":
                         _json(root / "configs/mixtures/focused.json", {"sources": self.mixture})}
        stack.enter_context(patch.object(curves, "focused_lock_sha256", return_value=_json(self.lock_path, self.lock)))
        self.geometry = {"batch_size": 2, "sequence_length": 6, "batches": 2}
        self.config = GPTConfig(sequence_len=8, n_layer=2, n_head=2, n_kv_head=1, n_embd=48,
                                vocab_size=encoding.n_vocab, window_pattern="L")
        self.dtype = str(COMPUTE_DTYPE).removeprefix("torch.")

    def _freeze(self):
        from scripts.diagnostics.__main__ import main

        path = self.root / "freeze.json"
        self.assertEqual(main(["--run-id", "fixture", "--output", str(path), "checkpoint-curve-freeze",
                               "--batch-size", "2", "--sequence-length", "6", "--batches", "2"]), 0)
        return path, json.loads(path.read_bytes())["freeze"]

    def _checkpoint(self, tag, step, *, planned=4, charged_delta=0, diagnostic=True,
                    seed=42, world=1, micro=2, resume=-1, omit_model_fields=()):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed if type(seed) is int else 42)
            model = GPT(self.config)
            model.init_weights()
            with torch.no_grad():
                model.lm_head.weight.mul_(step + 1)
        model.eval()
        directory = self.cache / "base_checkpoints" / tag
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"model_{step:06d}.pt"
        torch.save(model.state_dict(), path)
        total_batch = self.config.sequence_len * 2
        rate = model.estimate_flops()
        parent = new_ledger()
        mixture = dict(load_mixture(str(self.root / "configs/mixtures/focused.json")))
        ledger = ledger_add_stage(new_ledger(), "base_train", rate * total_batch * step + charged_delta,
                                  run="dummy", model_tag=tag, step=step, tokens=total_batch * step,
                                  data={"pretrain": self.fingerprints}, mixture=mixture, init_from="")
        meta = {"step": step, "user_config": {"run": "dummy", "diagnostics_run_id": f"registered-{tag}" if diagnostic else None,
                "model_tag": tag, "num_iterations": planned, "seed": seed, "device_batch_size": micro,
                "resume_from_step": resume},
                "max_seq_len": self.config.sequence_len, "world_size": world, "device_batch_size": micro,
                "model_config": {name: value for name, value in asdict(self.config).items() if name not in omit_model_fields},
                "batch_size": 2, "total_batch_size": total_batch,
                "parent_ledger": parent, "compute_ledger": ledger, "mixture": mixture,
                "loop_state": {"min_val_bpb": math.inf}}
        return {"tag": tag, "step": step, "run_id": f"registered-{tag}" if diagnostic else "dummy",
                "metadata_sha256": _json(directory / f"meta_{step:06d}.json", meta),
                "nominal_cap_flops": rate * total_batch * planned + 19}, model

    def _registration(self, freeze, left, right):
        path = self.root / "registration.json"
        pin = _json(path, {"schema_version": 1, "freeze": {"receipt": freeze.name, "receipt_sha256": sha256(freeze)},
                          "arms": [{"label": "control", "checkpoints": left}, {"label": "candidate", "checkpoints": right}]})
        return SimpleNamespace(run_id="sample", manifest=path, manifest_sha256=pin, device="cpu", dtype=self.dtype)

    def test_real_stock_packing_loss_and_alignment(self):
        from scripts.diagnostics.__main__ import main

        freeze, inputs = self._freeze()
        self.assertEqual(inputs["streams"]["math"]["aliases_without_validation"], ["catalog_finemath_missing"])
        self.assertEqual(inputs["streams"]["math"]["active_aliases"], ["catalog_finemath_a"])
        self.assertEqual(inputs["streams"]["python"]["aliases_fetched_past_epoch_one"], ["catalog_codeparrot_a"])
        early, model = self._checkpoint("control", 1)
        mid, _ = self._checkpoint("control", 3)
        late, _ = self._checkpoint("candidate-long", 4, diagnostic=False)
        short, _ = self._checkpoint("candidate-short", 2, planned=2)
        args = self._registration(freeze, [mid, early], [late, short, early])
        output = self.root / "curve.json"
        with patch.object(curves, "_evaluate", wraps=curves._evaluate) as evaluate, patch.object(curves, "_freeze", wraps=curves._freeze) as pack:
            self.assertEqual(main(["--run-id", args.run_id, "--output", str(output), "checkpoint-curve",
                                   "--manifest", str(args.manifest), "--manifest-sha256", args.manifest_sha256,
                                   "--device", args.device, "--dtype", args.dtype]), 0)
        self.assertEqual(evaluate.call_count, 4)  # Evaluate the checkpoint shared by both curves once.
        self.assertEqual(pack.call_count, 1)
        report = json.loads(output.read_bytes())
        left, right = report["arms"]
        self.assertEqual(left["trajectory"], "single_registered_schedule")
        self.assertEqual(right["trajectory"], "independent_schedules")
        self.assertEqual(left["observed_endpoint_change"]["from_checkpoint_id"], "base:control:1")
        self.assertEqual(left["observed_endpoint_change"]["disposition"], "within_registered_schedule")
        self.assertEqual(right["observed_endpoint_change"]["disposition"], "independent_schedules_descriptive_only")
        self.assertEqual(left["points"][0]["completed_flops"], model.estimate_flops() * 16)
        self.assertEqual(left["points"][0]["metadata_sha256"], early["metadata_sha256"])
        self.assertNotIn("checkpoint_sha256", left["points"][0])
        self.assertEqual(right["points"][-1]["unused_at_scheduled_end_flops"], 19)
        alignment = report["alignment"]
        self.assertEqual(len(alignment["exact_pairs"]), 1)
        self.assertEqual(alignment["exact_pairs"][0]["right_minus_left_bpb"], dict.fromkeys(("web", "math", "python"), 0.0))
        self.assertEqual(alignment["exact_pairs"][0]["training_comparison"]["status"], "matched_seed_and_packing")
        self.assertEqual(alignment["unmatched_left"][0]["lower"]["checkpoint_id"], "base:candidate-short:2")
        self.assertEqual(alignment["unmatched_left"][0]["upper"]["checkpoint_id"], "base:candidate-long:4")
        self.assertIsNone(alignment["unmatched_right"][-1]["upper"])
        _, packed, *_ = curves._freeze(self.cache, self.geometry)
        for domain, (data, _) in packed.items():
            observed = left["points"][0]["domains"][domain]
            self.assertAlmostEqual(observed["bpb"], evaluate_bpb(model, [xy.unbind() for xy in data], 2, self.token_bytes), places=7)
            counts = self.token_bytes[data[:, 1]]
            self.assertEqual(observed["target_bytes"], counts.sum().item())
            self.assertEqual(observed["loss_target_count"], (counts > 0).sum().item())
            if domain == "web":
                self.assertLess(observed["loss_target_count"], inputs["streams"][domain]["target_positions"])
            self.assertAlmostEqual(observed["bpb"], observed["loss_sum_nats"] / (math.log(2) * observed["target_bytes"]))
            self.assertEqual(inputs["streams"][domain]["tensor_sha256"], hashlib.sha256(data.numpy().astype("<i8")).hexdigest())

    def test_stable_curve_reload_rebuilds_only_the_configured_rotary_buffers(self):
        stock = self.config
        ids = torch.arange(6).view(1, -1)
        open_file = open

        def guarded_open(path, *args, **kwargs):
            stream = open_file(path, *args, **kwargs)
            if path in (weights, str(weights)):
                for name in ("read", "readinto"):
                    orig_read = getattr(stream, name)

                    def guarded_read(*args, read=orig_read, **kwargs):
                        self.assertTrue(torch_load.called, "checkpoint payload read before torch.load")
                        return read(*args, **kwargs)

                    setattr(stream, name, guarded_read)
            return stream

        for base in (10000.0, None):
            with self.subTest(base=base), torch.inference_mode():
                self.config = replace(stock, rope_base=base, logit_softcap=2.0)
                tag = f"rope-{base}"
                _, native = self._checkpoint(tag, 1)
                weights = self.cache / "base_checkpoints" / tag / "model_000001.pt"
                with (patch("builtins.open", guarded_open), patch("io.open", guarded_open),
                      patch.object(torch, "load", wraps=torch.load) as torch_load):
                    restored = curves._load_model(weights, asdict(self.config), torch.device("cpu"))
                torch_load.assert_called_once()
                self.assertEqual(asdict(restored.config), asdict(native.config))
                if base is None:
                    self.assertIsNone(restored.cos)
                    self.assertIsNone(restored.sin)
                else:
                    self.assertTrue(torch.equal(restored.cos, native.cos))
                    self.assertTrue(torch.equal(restored.sin, native.sin))
                self.assertTrue(torch.equal(restored(ids), native(ids)))

    def test_exact_compute_is_not_a_seed_or_packing_match(self):
        freeze, _ = self._freeze()
        left, _ = self._checkpoint("control-default-seed", 1, seed=None)
        right, _ = self._checkpoint("candidate-ddp", 1, seed=137, world=2, micro=1)
        late, _ = self._checkpoint("candidate-long", 2, seed=None, world=1, micro=1)
        report = curves._run(self._registration(freeze, [left], [right, late]))
        first = report["arms"][0]["points"][0]
        self.assertIsNone(first["saved_seed"])
        self.assertEqual(first["seed"], 42)
        self.assertEqual(first["training_layout"], {"world_size": 1, "device_batch_size": 2, "batch_size": 2,
                         "sequence_length": 8, "positions_per_update": 16, "accumulation": 1})
        pair = report["alignment"]["exact_pairs"][0]["training_comparison"]
        self.assertEqual(pair["status"], "descriptive_only_unmatched_training_controls")
        self.assertEqual(set(pair["mismatched_fields"]), {"seed", "world_size", "device_batch_size"})
        change = report["arms"][1]["observed_endpoint_change"]
        self.assertEqual(change["disposition"], "independent_schedules_descriptive_only")
        self.assertIn("accumulation", change["training_comparison"]["mismatched_fields"])

    def test_in_place_resume_stays_visible_but_cannot_establish_a_continuous_schedule(self):
        freeze, _ = self._freeze()
        before, _ = self._checkpoint("interrupted", 1, omit_model_fields=(*MODEL_TREATMENT_FIELDS, "window_pattern"))
        after, _ = self._checkpoint("interrupted", 3, resume=2)
        clean, _ = self._checkpoint("uninterrupted", 3)
        report = curves._run(self._registration(freeze, [before, after], [clean]))
        left = report["arms"][0]
        self.assertEqual(left["trajectory"], "interrupted_schedule")
        self.assertEqual(left["model_config"], asdict(self.config))
        self.assertEqual([point["resumed_from_step"] for point in left["points"]], [None, 2])
        change = left["observed_endpoint_change"]
        self.assertEqual(change["disposition"], "interrupted_schedule_descriptive_only")
        exact, = report["alignment"]["exact_pairs"]
        self.assertEqual(exact["training_comparison"]["status"], "descriptive_only_interrupted_trajectory")
        self.assertEqual(exact["training_comparison"]["mismatched_fields"], [])
        self.assertEqual(exact["completed_flops"], left["points"][1]["completed_flops"])
        self.assertEqual(set(exact["right_minus_left_bpb"]), {"web", "math", "python"})
        self.assertIn("bpb", left["points"][1]["domains"]["web"])
        invalid, _ = self._checkpoint("invalid", 1, resume=2)
        with self.assertRaisesRegex(ValueError, "invalid native resume boundary"):
            curves._run(self._registration(freeze, [invalid], [clean]))

    def test_invalid_native_seed_has_a_distinct_error(self):
        _, _, mixture, fingerprints = curves._freeze(self.cache, self.geometry)
        bad, _ = self._checkpoint("invalid-seed", 1, seed=True)
        evidence = {"vocab_size": self.config.vocab_size, "geometry": self.geometry}
        with self.assertRaisesRegex(ValueError, "invalid native training seed metadata"):
            curves._point(self.cache, bad, evidence, mixture, fingerprints, {})

    def test_partial_treatment_or_new_config_with_legacy_omission_is_rejected(self):
        mixture = dict(load_mixture(str(self.root / "configs/mixtures/focused.json")))
        evidence = {"vocab_size": self.config.vocab_size, "geometry": self.geometry}
        for omitted in ("qk_scale", "window_pattern"):
            with self.subTest(omitted=omitted):
                slot, _ = self._checkpoint(omitted, 1, omit_model_fields=(omitted,))
                with self.assertRaisesRegex(ValueError, "not fully resolved"):
                    curves._point(self.cache, slot, evidence, mixture, self.fingerprints, {})

    def test_freeze_refuses_one_token_geometry_and_distributed_process(self):
        with self.assertRaisesRegex(ValueError, "sequence_length must be at least 2"):
            curves._freeze(self.cache, self.geometry | {"sequence_length": 1})
        with patch.dict(os.environ, WORLD_SIZE="2"), self.assertRaisesRegex(ValueError, "single process outside torchrun"):
            curves._cache()

    def test_refuses_pins_symlink_drift_and_wrong_ledger(self):
        freeze, _ = self._freeze()
        left, _ = self._checkpoint("control", 1)
        right, _ = self._checkpoint("candidate", 2, charged_delta=1)
        args = self._registration(freeze, [left], [right])
        with self.assertRaisesRegex(ValueError, "registration digest mismatch"):
            curves._run(SimpleNamespace(**(vars(args) | {"manifest_sha256": "f" * 64})))
        with self.assertRaisesRegex(ValueError, "FLOPs ledger differs"):
            curves._run(args)
        right, _ = self._checkpoint("candidate", 2)
        cap_error = right | {"nominal_cap_flops": 1}
        with self.assertRaisesRegex(ValueError, "exceeds its nominal cap"):
            curves._run(self._registration(freeze, [left], [cap_error]))
        with self.assertRaisesRegex(ValueError, "checkpoint identity differs"):
            curves._run(self._registration(freeze, [left], [right | {"run_id": "other"}]))
        with self.assertRaisesRegex(ValueError, "metadata digest mismatch"):
            curves._run(self._registration(freeze, [left], [right | {"metadata_sha256": "a" * 64}]))
        checkpoint = self.cache / "base_checkpoints" / "candidate" / "model_000002.pt"
        moved = checkpoint.with_suffix(".backup")
        checkpoint.rename(moved)
        checkpoint.symlink_to(moved)
        with self.assertRaisesRegex(ValueError, "checkpoint and metadata must be native files"):
            curves._run(self._registration(freeze, [left], [right]))
        checkpoint.unlink()
        moved.rename(checkpoint)
        args = self._registration(freeze, [left], [right])
        val = self.built["fineweb"] / "val/part_00000.parquet"
        same = val.with_suffix(".backup")
        val.rename(same)
        val.symlink_to(same)
        with self.assertRaisesRegex(ValueError, "payload escapes its built alias"):
            curves._run(args)
        val.unlink()
        write_parquet_docs(["changed", "b", "web web"], str(val), row_group_size=2)
        with self.assertRaisesRegex(ValueError, "validation logical payload digest differs"):
            curves._run(args)

    def test_no_positive_bytes_is_failure(self):
        torch.save(torch.zeros_like(self.token_bytes), self.map_path)
        self.lock["token_bytes_sha256"] = sha256(self.map_path)
        with patch.object(curves, "focused_lock_sha256", return_value=_json(self.lock_path, self.lock)), self.assertRaisesRegex(ValueError, "no positive-byte targets"):
            curves._freeze(self.cache, self.geometry)

    def test_large_adjacent_charges_do_not_match_even_when_stock_floats_equal(self):
        charge = 2**58
        self.assertEqual(float(charge), float(charge + 1))
        left = [{"checkpoint_id": "base:a:1", "completed_flops": charge}]
        right = [{"checkpoint_id": "base:b:1", "completed_flops": charge + 1}]
        aligned = curves._alignment(left, right)
        self.assertEqual(aligned["exact_pairs"], [])
        self.assertEqual(aligned["unmatched_left"][0]["upper"], right[0])
        self.assertEqual(aligned["unmatched_right"][0]["lower"], left[0])
