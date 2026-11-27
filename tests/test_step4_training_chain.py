"""Tiny post-admission integration; synthetic artifacts are never launch evidence."""

from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from scripts import experiment
from scripts.diagnostics.__main__ import main as diagnostics


CONTEXT = 16
ACCUMULATION = 2
PT_STEPS, SFT_STEPS = 2, 2
SEED = 137
RUN_ID = "tiny-training-chain"
PT_SOURCE, SFT_SOURCE = "fixture_pt", "fixture_sft"
PT_TAG, SFT_TAG = "tiny_pt", "tiny_sft"
PROJECTION_OWNERS = (0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 10, 11)
ENV = {
    "CUDA_VISIBLE_DEVICES": "", "NANOCHAT_DTYPE": "float32", "TORCH_COMPILE_DISABLE": "1",
    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1",
    **experiment.OFFLINE,
}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, value):
    path.write_text(json.dumps(value, allow_nan=False) + "\n", encoding="utf-8")


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _fixture(base):
    from nanochat.dataset import write_parquet_docs
    from nanochat.tokenizer import RustBPETokenizer

    docs = [f"Row {i}: Tiny rabbits count carrots. 1+1 = 2.\n" for i in range(128)]
    tokenizer = RustBPETokenizer.train_from_iterator(iter(docs), vocab_size=288)
    tokenizer.save(base / "tokenizer")
    specials = {tokenizer.encode_special(s) for s in tokenizer.get_special_tokens()}
    sizes = [0 if i in specials else len(tokenizer.decode_single_token_bytes(i))
             for i in range(tokenizer.get_vocab_size())]
    torch.save(torch.tensor(sizes, dtype=torch.int32), base / "tokenizer/token_bytes.pt")

    pt = base / "data" / PT_SOURCE
    train_pt, val_pt = pt / "train/00000.parquet", pt / "val/00000.parquet"
    write_parquet_docs(docs, str(train_pt), row_group_size=32)
    write_parquet_docs(["Two small carrots. 1+1 = 2."], str(val_pt))
    sft = base / "data/sft" / SFT_SOURCE
    sft.mkdir(parents=True)
    train_sft, val_sft = sft / "train.jsonl", sft / "val.jsonl"
    train_sft.write_text("".join(json.dumps({"question": f"{i}+1", "answer": str(i + 1)}) + "\n"
                                 for i in range(120)), encoding="utf-8")
    _write(val_sft, {"question": "2+2", "answer": "4"})
    pins = {}
    for kind, source, directory, payloads in (
        ("pretrain", PT_SOURCE, pt, (train_pt, val_pt)),
        ("sft", SFT_SOURCE, sft, (train_sft, val_sft)),
    ):
        fingerprint = sha256("".join(map(_digest, payloads)).encode()).hexdigest()
        _write(directory / "manifest.json", {"fingerprint": fingerprint, "scope": "synthetic_test_fixture"})
        pins[kind] = {source: fingerprint}
    return tokenizer, pins


def _plan(base, evidence, vocab_size, pins):
    from nanochat.gpt import GPT, build_model_config, model_architecture_argv

    architecture = dict(depth=12, aspect_ratio=4, head_dim=12, max_seq_len=CONTEXT,
                        n_kv_head=2, mlp_type="swiglu", shared_depth=True)
    config = build_model_config(vocab_size=vocab_size, **architecture)
    with torch.device("meta"):
        flops_per_position = GPT(config).estimate_flops()
    plan = dict(action="train", run_id=RUN_ID, seed=SEED, model_config=asdict(config),
                cache_dir=str(base), evidence_dir=str(evidence), source_revision=experiment.source_revision(),
                layout=dict(device="cpu", dtype="float32", backend="PyTorch SDPA", world_size=1),
                flops_per_position=flops_per_position,
                lineage_cap_flops=(PT_STEPS + SFT_STEPS) * ACCUMULATION * CONTEXT * flops_per_position)
    layout = dict(batch=ACCUMULATION, micro=1, accumulation=ACCUMULATION)
    pt = experiment._training_stage(
        plan, "base", tag=PT_TAG, steps=PT_STEPS, **layout, architecture=model_architecture_argv(**architecture),
        flags=dict(model_tag=PT_TAG, seed=SEED, mixture=f"{PT_SOURCE}:1", warmup_steps=0,
                   eval_every=PT_STEPS, eval_tokens=CONTEXT, sample_every=-1),
        data={"pretrain": pins["pretrain"]}, observe={"consumed_max_steps": PT_STEPS},
    )
    sft = experiment._training_stage(
        plan, "sft", tag=SFT_TAG, steps=SFT_STEPS, **layout, parent=pt["checkpoint_id"],
        flags=dict(source="base", model_tag=PT_TAG, model_step=PT_STEPS, output_tag=SFT_TAG,
                   mixture=f"{SFT_SOURCE}:1", max_seq_len=CONTEXT, load_optimizer=1,
                   val_every=-1, eval_every=-1, eval_tokens=CONTEXT, final_lr_frac=0.25),
        data={"sft": pins["sft"]}, observe={"consumed_max_steps": SFT_STEPS},
    )
    return plan | {"stages": [pt, sft]}


class Step4TrainingChainTest(unittest.TestCase):
    def _diagnostic(self, output, command, *args):
        argv = ["--run-id", RUN_ID, "--output", str(output), command, *map(str, args)]
        code = diagnostics(argv)
        self.assertEqual(code, 0, output.read_text(encoding="utf-8") if output.exists() else argv)
        result = _read(output)
        self.assertEqual(result["status"], "ok", result)
        return result

    def _assert_replay(self, stage, record, meta_path, evidence):
        kind, _, raw_step = record["checkpoint_id"].split(":")
        steps = int(raw_step)
        batches = steps * ACCUMULATION
        prefetch = int(kind == "sft")
        trace_args = ("--mixture", stage["user_config"]["mixture"], "--seq-len", CONTEXT, "--microbatch", 1,
                      "--world-size", 1, "--accumulation", ACCUMULATION, "--horizon", steps,
                      "--max-batches", batches + prefetch)
        if prefetch:
            trace_args += ("--num-iterations", steps)
        command = "exposure-pt" if kind == "base" else "exposure-sft"
        left, right = (evidence / f"{kind}-{arm}.json" for arm in ("first", "second"))
        self._diagnostic(left, command, *trace_args)
        emitted = self._diagnostic(right, command, *trace_args)
        consumed_path = evidence / f"{kind}-consumed" / f"consumed_{kind}_{steps:06d}_rank0.json"
        replay = self._diagnostic(evidence / f"{kind}-replay.json", "replay", "--left", left, "--right", right,
                                  "--checkpoint-meta", meta_path, "--consumed-receipt", consumed_path)
        positions = batches * CONTEXT
        self.assertEqual(replay["checkpoint"]["model_sha256"], record["checkpoint_sha256"])
        self.assertEqual(replay["checkpoint"]["meta_sha256"], record["metadata_sha256"])
        self.assertTrue(all(check["matches"] is True for check in replay["checkpoint_layout"].values()))
        boundary = replay["consumed_boundary"]
        self.assertEqual((boundary["start_step"], boundary["completed_step"], boundary["padded_positions"],
                          boundary["ranks"]), (0, steps, positions, [0]))
        comparison = replay["comparison"]
        self.assertEqual(comparison["result"], "match")
        self.assertEqual(comparison["common_batches_per_rank"], {"0": batches})
        self.assertEqual(comparison["common_diagnostic_only_batches_excluded_per_rank"], {"0": prefetch})
        stream = emitted["stream"]
        self.assertEqual(stream["training_comparable_through_batch"], batches)
        self.assertEqual(set(stream["per_rank"]), {"0"})
        rank = stream["per_rank"]["0"]
        self.assertEqual(rank["batches_replayed"], batches + prefetch)
        consumed = _read(consumed_path)
        self.assertEqual(consumed["rank"], 0)
        keys = {str(i) for i in range(1, batches + 1)}
        digests = rank["batch_digests"]
        self.assertEqual(consumed["batch_digests"], {key: digests[key] for key in keys})
        totals = rank["horizons"][str(steps)]
        self.assertEqual(totals["padded_input_positions"], positions)
        self.assertEqual(totals["padded_target_positions"], positions)
        if prefetch:
            # The cap flags the last consumed batch. The extra fetched batch never joins that boundary.
            self.assertEqual(rank["first_stop_flag_batch"], batches)
            self.assertEqual(stream["stock_sft_completed_loop_steps_inferred"], steps)
            self.assertEqual(set(digests) - keys, {str(batches + 1)})
            self.assertEqual(rank["terminal_exposure"]["padded_target_positions"], positions + CONTEXT)
            self.assertGreater(totals["loss_valid_targets"], 0)
            self.assertGreater(totals["ignored_targets"], 0)
            self.assertEqual(totals["loss_valid_targets"] + totals["ignored_targets"], positions)
            self.assertTrue(all(d["mask"] for d in digests.values()))
        else:
            self.assertEqual(set(digests), keys)
            self.assertTrue(all(d["mask"] is None for d in digests.values()))

    def _restore(self, record, stage, plan, base):
        from nanochat.checkpoint_manager import build_model

        identity = record["checkpoint_id"]
        model_path, meta_path = experiment._checkpoint_paths(base, identity)
        step = int(identity.rsplit(":", 1)[1])
        optimizer_path = model_path.with_name(f"optim_{step:06d}_rank0.pt")
        self.assertEqual({p.name for p in model_path.parent.iterdir()},
                         {model_path.name, meta_path.name, optimizer_path.name})
        self.assertEqual(record["checkpoint_sha256"], _digest(model_path))
        self.assertEqual(record["metadata_sha256"], _digest(meta_path))
        self.assertEqual(record["optimizer_sha256"], {optimizer_path.name: _digest(optimizer_path)})
        model, _, meta = build_model(model_path.parent, step, torch.device("cpu"), phase="eval")
        self.assertFalse(model.training)
        self.assertEqual(asdict(model.config), plan["model_config"])
        self.assertEqual(model.block_sources, PROJECTION_OWNERS)
        self.assertEqual(model.transformer.h[0].attn.c_k.weight.shape, (24, 48))
        mlp = model.transformer.h[0].mlp
        self.assertEqual(mlp.c_fc.weight.shape, (128, 48))
        self.assertEqual(mlp.c_gate.weight.shape, (128, 48))
        self.assertEqual(mlp.c_proj.weight.shape, (48, 128))
        self.assertTrue(all(model.transformer.h[i].mlp is None for i in range(6, 10)))
        self.assertEqual(meta["step"], step)
        self.assertEqual(meta["total_batch_size"], CONTEXT * ACCUMULATION)
        self.assertTrue(math.isfinite(meta["val_bpb"]))
        tail = meta["compute_ledger"]["stages"][-1]
        self.assertEqual((tail["step"], tail["tokens"], tail["flops"], tail["data"]),
                         (step, step * CONTEXT * ACCUMULATION, stage["flops"], stage["data"]))

        optimizer = model.setup_optimizer()
        saved = torch.load(optimizer_path, map_location="cpu", weights_only=True)
        optimizer.load_state_dict(saved)
        names = {id(param): name for name, param in model.named_parameters()}
        groups = [(g["kind"], tuple(names[id(p)] for p in g["params"])) for g in optimizer.param_groups]
        self.assertIn(("adamw", ("lm_head.weight",)), groups)
        head = optimizer.state[model.lm_head.weight]
        for name in ("exp_avg", "exp_avg_sq"):
            self.assertEqual(head[name].shape, model.lm_head.weight.shape)
            self.assertTrue(torch.isfinite(head[name]).all() and torch.count_nonzero(head[name]))
        for group in optimizer.param_groups:
            if group["kind"] == "muon":
                param = group["params"][0]
                self.assertEqual(optimizer.state[param]["momentum_buffer"].shape,
                                 (len(group["params"]), *param.shape))
        return model, meta, meta_path, groups, int(head["step"])

    def _assert_inference(self, record, tokenizer, evidence):
        identity = record["checkpoint_id"]
        expression, answer = (tokenizer.encode(text) for text in ("1+1", "2"))
        self.assertEqual(tokenizer.decode(expression), "1+1")
        self.assertEqual(tokenizer.decode(answer), "2")
        runtime = self._diagnostic(evidence / "runtime.json", "runtime", "--checkpoint", identity,
                                   "--device", "cpu", "--length", CONTEXT, "--seed", SEED)
        self.assertEqual(runtime["origin"]["type"], "official_strict_checkpoint_load")
        self.assertEqual(runtime["model"]["logical_attention_calls"], 12)
        self.assertEqual(runtime["model"]["block_projection_sources"], list(PROJECTION_OWNERS))
        self.assertEqual(runtime["checkpoint"]["model_sha256"], record["checkpoint_sha256"])
        self.assertEqual(runtime["checkpoint"]["meta_sha256"], record["metadata_sha256"])
        parity = runtime["parity"]
        self.assertTrue(parity["ragged"])
        self.assertTrue(all(check["ok"] for check in parity["ordinary"].values()))
        self.assertTrue(all(check["ok"] for row in parity["ragged"] for check in row["checks"].values()))
        self.assertTrue(parity["engine"]["greedy"]["ok"])
        tool = parity["engine"]["scripted_tool_and_terminals"]
        self.assertIsNotNone(tool)
        self.assertTrue(tool["ok"])
        self.assertEqual(tool["forced_columns"], len(answer) + 2)

        examples = evidence / "frozen-tokens.json"
        tokens = [tokenizer.get_bos_token_id(), *expression, *answer]
        _write(examples, [{"id": "tiny-sum", "tokens": tokens, "mask": [0] * (1 + len(expression)) + [1] * len(answer)}])
        loop = self._diagnostic(evidence / "loop.json", "loop-probe", "--model", identity,
                                "--examples", examples, "--device", "cpu", "--tolerance", "0")
        self.assertEqual(loop["checkpoint"]["model_sha256"], record["checkpoint_sha256"])
        self.assertEqual(loop["checkpoint"]["meta_sha256"], record["metadata_sha256"])
        self.assertTrue(loop["two_pass_stock_parity"])
        (row,) = loop["examples"]
        self.assertEqual(row["valid_targets"], len(answer))
        self.assertEqual(row["two_pass_vs_stock_max_abs_logit_error"], 0)
        self.assertEqual(tuple(map(len, row["visit_activation_rms"])), (4, 8))
        self.assertTrue(math.isfinite(row["second_pass_delta_rms"]))
        self.assertGreater(row["second_pass_delta_rms"], 0)
        for visits, slots in zip(row["logical_visits"], ((*range(6), 10, 11), range(12)), strict=True):
            self.assertEqual([(v["slot"], v["matrix_owner"]) for v in visits],
                             [(slot, PROJECTION_OWNERS[slot]) for slot in slots])
            self.assertTrue(all(math.isfinite(v[k]) and v[k] >= 0 for v in visits
                                for k in ("output_rms", "residual_change_rms")))

    def test_stock_pt_to_warm_sft(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        with TemporaryDirectory(prefix="nanochat-training-chain-") as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp).resolve()
            base, evidence = root / "cache", root / "evidence"
            evidence.mkdir()
            with patch.dict(os.environ, ENV | {"NANOCHAT_BASE_DIR": str(base), "XDG_CACHE_HOME": str(root / "xdg")}):
                tokenizer, pins = _fixture(base)
                plan = _plan(base, evidence, tokenizer.get_vocab_size(), pins)
                env = experiment._environment(plan)
                verified = evidence / "recipe.json"
                _write(verified, {"status": "passed", "exposure": {"status": "passed", "pretrain_weights": [[PT_SOURCE, 1.0]]}})
                # Start after admission; the resolver still rejects this fixture as a real launch.
                with self.assertRaisesRegex(ValueError, "active focused recipe lock"):
                    experiment.resolve(dict(schema_version=1, run_id=RUN_ID, action="prepare", workers=1, prepare_rl=False,
                                            cache_dir=str(base), evidence_dir=str(evidence), lock_sha256=_digest(verified)),
                                       revision=plan["source_revision"])
                lock = _read(experiment.ROOT / experiment.LOCK)
                with self.assertRaisesRegex(ValueError, "digest mismatch.*tokenizer.pkl"):
                    experiment._tokenizer(lock, base)

                times = {}
                try:
                    records = experiment._train_action(plan, {"sft": {"recipe": "locked-aliases"}},
                                                       experiment.ROOT, env, base, evidence, times)
                except ValueError as exc:
                    logs = "\n".join(p.read_text(encoding="utf-8") for p in sorted(evidence.glob("*.log")))
                    self.fail(f"{exc}\n{logs}")
                self.assertEqual(set(times), {"base", "sft"})
                pt, sft = records
                self.assertEqual(pt["checkpoint_id"], f"base:{PT_TAG}:{PT_STEPS}")
                self.assertEqual(sft["checkpoint_id"], f"sft:{SFT_TAG}:{SFT_STEPS}")
                self.assertEqual(sft["warm_start"], {"requested": True, "rank_zero_reported_load": True})
                pt_stage, sft_stage = plan["stages"]
                pt_model, pt_meta, pt_path, pt_groups, pt_updates = self._restore(pt, pt_stage, plan, base)
                model, sft_meta, sft_path, groups, updates = self._restore(sft, sft_stage, plan, base)
                self.assertEqual(pt_meta["user_config"]["seed"], SEED)
                self.assertEqual(sft_meta["compute_ledger"]["stages"][:-1], pt_meta["compute_ledger"]["stages"])
                self.assertEqual(sft_meta["compute_ledger"]["stages"][-1]["parent"], pt["checkpoint_id"])
                self.assertEqual(pt_meta["compute_ledger"]["train_flops"], pt["lineage_flops"])
                self.assertEqual(sft_meta["compute_ledger"]["train_flops"], sft["lineage_flops"])
                self.assertEqual((pt["lineage_flops"], sft["lineage_flops"]),
                                 (pt_stage["flops"], pt_stage["flops"] + sft_stage["flops"]))
                self.assertEqual(groups, pt_groups)
                self.assertEqual((pt_updates, updates), (PT_STEPS, PT_STEPS + SFT_STEPS))
                self.assertFalse(torch.equal(model.lm_head.weight, pt_model.lm_head.weight))
                self._assert_replay(pt_stage, pt, pt_path, evidence)
                self._assert_replay(sft_stage, sft, sft_path, evidence)
                self._assert_inference(sft, tokenizer, evidence)
