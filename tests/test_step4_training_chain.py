"""Exercise the native training chain with synthetic artifacts."""

from dataclasses import asdict
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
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
GRADIENT_NAMES = (
    "transformer.h.0.attn.c_q.weight",
    "transformer.h.0.attn.c_proj.weight",
    "transformer.h.0.mlp.c_fc.weight",
)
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


def _plan(base, evidence, vocab_size, pins, topology, *, matrix_optimizer, save_every=-1, model_context=CONTEXT,
          model_treatment=None):
    from nanochat.gpt import GPT, build_model_config, model_architecture_argv

    architecture = dict(depth=12, aspect_ratio=4, head_dim=12, max_seq_len=model_context,
                        n_kv_head=2, mlp_type="swiglu")
    architecture.update(model_treatment or {})
    if topology is not None:
        architecture[topology] = True
    config = build_model_config(vocab_size=vocab_size, **architecture)
    with torch.device("meta"):
        flops_per_position = GPT(config).estimate_flops()
    plan = dict(action="train", run_id=RUN_ID, seed=SEED, model_config=asdict(config),
                selection_bound=True,
                cache_dir=str(base), evidence_dir=str(evidence), source_revision=experiment.source_revision(),
                layout=dict(device="cpu", dtype="float32", backend="PyTorch SDPA", world_size=1),
                flops_per_position=flops_per_position,
                lineage_cap_flops=(PT_STEPS * model_context + SFT_STEPS * CONTEXT) * ACCUMULATION * flops_per_position)
    layout = dict(batch=ACCUMULATION, micro=1, accumulation=ACCUMULATION)
    matrix_policy = (dict(matrix_optimizer="adamw", matrix_weight_decay=0.1, matrix_lr=0.0006)
                     if matrix_optimizer == "adamw" else {})
    mixture = base / "fixture-mixture.json"
    _write(mixture, {"sources": {PT_SOURCE: 1}})
    observe = ({"telemetry": {"start": 0, "steps": 1, "gradient_names": list(GRADIENT_NAMES)}}
               if model_treatment else None)
    pt = experiment._training_stage(
        plan, "base", tag=PT_TAG, steps=PT_STEPS, **layout, architecture=model_architecture_argv(**architecture),
        flags=dict(model_tag=PT_TAG, seed=SEED, mixture=str(mixture), warmup_steps=0,
                   eval_every=PT_STEPS, eval_tokens=model_context, sample_every=-1, **matrix_policy),
        data={"pretrain": pins["pretrain"]}, save_every=save_every, observe=observe,
    )
    sft = experiment._training_stage(
        plan, "sft", tag=SFT_TAG, steps=SFT_STEPS, **layout, parent=pt["checkpoint_id"],
        flags=dict(source="base", model_tag=PT_TAG, model_step=PT_STEPS, output_tag=SFT_TAG,
                   mixture=f"{SFT_SOURCE}:1", max_seq_len=CONTEXT, load_optimizer=int(matrix_optimizer == "muon"),
                   matrix_lr=0.02, val_every=-1, eval_every=-1, eval_tokens=CONTEXT, final_lr_frac=0.25),
        data={"sft": pins["sft"]}, observe=observe,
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

    def _assert_replay(self, stage, record, meta_path, evidence, seq_len):
        kind, _, raw_step = record["checkpoint_id"].split(":")
        steps = int(raw_step)
        batches = steps * ACCUMULATION
        prefetch = int(kind == "sft")
        trace_args = ("--mixture", stage["user_config"]["mixture"], "--seq-len", seq_len, "--microbatch", 1,
                      "--world-size", 1, "--accumulation", ACCUMULATION, "--horizon", steps,
                      "--max-batches", batches + prefetch)
        if prefetch:
            trace_args += ("--num-iterations", steps)
        command = "exposure-pt" if kind == "base" else "exposure-sft"
        left, right = (evidence / f"{kind}-{arm}.json" for arm in ("first", "second"))
        self._diagnostic(left, command, *trace_args)
        emitted = self._diagnostic(right, command, *trace_args)
        consumed_path = evidence / f"{kind}-consumed" / f"consumed_{kind}_{steps:06d}_rank0.json"
        self.assertEqual(record["consumed_receipts"], [{"path": str(consumed_path), "sha256": _digest(consumed_path)}])
        replay = self._diagnostic(evidence / f"{kind}-replay.json", "replay", "--left", left, "--right", right,
                                  "--checkpoint-meta", meta_path, "--consumed-receipt", consumed_path)
        positions = batches * seq_len
        self.assertEqual(replay["checkpoint"]["step"], steps)
        self.assertTrue(replay["checkpoint"]["model_present"])
        self.assertEqual(replay["checkpoint"]["optimizer_shards_present"], [f"optim_{steps:06d}_rank0.pt"])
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
        self.assertEqual(consumed["checkpoint_meta_sha256"], record["metadata_sha256"])
        keys = {str(i) for i in range(1, batches + 1)}
        digests = rank["batch_digests"]
        self.assertEqual(consumed["batch_digests"], {key: digests[key] for key in keys})
        totals = rank["horizons"][str(steps)]
        self.assertEqual(totals["padded_input_positions"], positions)
        self.assertEqual(totals["padded_target_positions"], positions)
        if prefetch:
            # The cap marks the last consumed batch, before the extra prefetched batch.
            self.assertEqual(rank["first_stop_flag_batch"], batches)
            self.assertEqual(stream["stock_sft_completed_loop_steps_inferred"], steps)
            self.assertEqual(set(digests) - keys, {str(batches + 1)})
            self.assertEqual(rank["terminal_exposure"]["padded_target_positions"], positions + seq_len)
            self.assertGreater(totals["loss_valid_targets"], 0)
            self.assertGreater(totals["ignored_targets"], 0)
            self.assertEqual(totals["loss_valid_targets"] + totals["ignored_targets"], positions)
            self.assertTrue(all(d["mask"] for d in digests.values()))
        else:
            self.assertEqual(set(digests), keys)
            self.assertTrue(all(d["mask"] is None for d in digests.values()))

    def _restore(self, record, stage, plan, base, owners):
        from nanochat.checkpoint_manager import build_model

        identity = record["checkpoint_id"]
        model_path, meta_path = experiment._checkpoint_paths(base, identity)
        step = int(identity.rsplit(":", 1)[1])
        optimizer_path = model_path.with_name(f"optim_{step:06d}_rank0.pt")
        self.assertEqual({p.name for p in model_path.parent.iterdir()},
                         {model_path.name, meta_path.name, optimizer_path.name})
        self.assertEqual(record["metadata_sha256"], _digest(meta_path))
        model, _, meta = build_model(model_path.parent, step, torch.device("cpu"), phase="eval")
        self.assertFalse(model.training)
        self.assertEqual(asdict(model.config), plan["model_config"])
        self.assertEqual(model.block_sources, owners)
        self.assertEqual(model.transformer.h[0].attn.c_k.weight.shape, (24, 48))
        mlp = model.transformer.h[0].mlp
        self.assertEqual(mlp.c_fc.weight.shape, (128, 48))
        self.assertEqual(mlp.c_gate.weight.shape, (128, 48))
        self.assertEqual(mlp.c_proj.weight.shape, (48, 128))
        for slot, (block, owner) in enumerate(zip(model.transformer.h, owners, strict=True)):
            self.assertEqual(block.attn.layer_idx, slot)
            self.assertEqual(block.mlp is not None, slot == owner)
            for projection in ("c_q", "c_k", "c_v", "c_proj"):
                self.assertEqual(hasattr(block.attn, projection), slot == owner)
            self.assertEqual(block.attn.ve_gate is not None, slot % 2 == 1)
        self.assertEqual(set(model.value_embeds), {"1", "3", "5", "7", "9", "11"})
        projection_weights = 2 * 48**2 + 2 * 48 * 24 + 3 * 48 * 128
        # Logits are trimmed after the full 64-aligned unembedding projection.
        padded_vocab = ((model.config.vocab_size + 63) // 64) * 64
        self.assertEqual(model.lm_head.weight.shape, (padded_vocab, 48))
        other_matmul_weights = padded_vocab * 48 + 6 * 12 * 2 + 24
        executed = 12 * projection_weights + other_matmul_weights
        self.assertEqual(model.num_matmul_params(), executed)
        self.assertEqual(model.num_stored_matmul_params(), len(set(owners)) * projection_weights + other_matmul_weights)
        self.assertEqual(plan["flops_per_position"], 6 * executed + 12 * 12 * 48 * model.config.sequence_len)
        seq_len = stage["user_config"].get("max_seq_len", model.config.sequence_len)
        self.assertEqual(meta["step"], step)
        self.assertEqual(meta["max_seq_len"], seq_len)
        self.assertEqual(meta["total_batch_size"], seq_len * ACCUMULATION)
        self.assertTrue(math.isfinite(meta["val_bpb"]))
        tail = meta["compute_ledger"]["stages"][-1]
        self.assertEqual((tail["step"], tail["tokens"], tail["flops"], tail["data"]),
                         (step, step * seq_len * ACCUMULATION, stage["flops"], stage["data"]))

        matrix_policy = {}
        if stage["user_config"].get("matrix_optimizer") == "adamw":
            self.assertEqual(meta["matrix_optimizer"], "adamw")
            self.assertEqual(meta["matrix_weight_decay"], 0.1)
            matrix_policy = {"matrix_optimizer": "adamw", "weight_decay": 0.1}
        optimizer = model.setup_optimizer(**matrix_policy)
        saved = torch.load(optimizer_path, map_location="cpu", weights_only=True)
        optimizer.load_state_dict(saved)
        names = {id(param): name for name, param in model.named_parameters()}
        groups = [(g["kind"], tuple(names[id(p)] for p in g["params"])) for g in optimizer.param_groups]
        self.assertEqual(sorted(name for _, group in groups for name in group), sorted(names.values()))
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
        if matrix_policy:
            self.assertTrue(all(group["kind"] == "adamw" for group in optimizer.param_groups))
            trunk = mlp.c_proj.weight
            (group,) = [group for group in optimizer.param_groups if any(p is trunk for p in group["params"])]
            self.assertEqual((group["betas"], group["eps"], group["weight_decay"]), ((0.9, 0.95), 1e-10, 0.1))
            trunk_state = optimizer.state[trunk]
            self.assertEqual(int(trunk_state["step"]), PT_STEPS)
            for name in ("exp_avg", "exp_avg_sq"):
                self.assertEqual(trunk_state[name].shape, trunk.shape)
                self.assertTrue(torch.isfinite(trunk_state[name]).all() and torch.count_nonzero(trunk_state[name]))
            self.assertNotIn("momentum_buffer", trunk_state)
        return model, meta, meta_path, groups, int(head["step"])

    def _assert_runtime(self, record, evidence, owners, config, tokenizer):
        identity = record["checkpoint_id"]
        answer = tokenizer.encode("2")
        runtime = self._diagnostic(evidence / "runtime.json", "runtime", "--checkpoint", identity,
                                   "--device", "cpu", "--length", CONTEXT, "--seed", SEED)
        self.assertEqual(runtime["origin"]["type"], "official_strict_checkpoint_load")
        self.assertEqual(runtime["model"]["config"], config)
        self.assertEqual(runtime["model"]["logical_attention_calls"], 12)
        self.assertEqual(runtime["model"]["block_projection_sources"], list(owners))
        checkpoint = runtime["checkpoint"]
        self.assertEqual(f"{checkpoint['stage']}:{checkpoint['tag']}:{checkpoint['step']}", identity)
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

    def _assert_inference(self, record, tokenizer, evidence, owners, first_pass_slots, visit_counts, config):
        self._assert_runtime(record, evidence, owners, config, tokenizer)
        identity = record["checkpoint_id"]
        expression, answer = (tokenizer.encode(text) for text in ("1+1", "2"))
        self.assertEqual(tokenizer.decode(expression), "1+1")
        self.assertEqual(tokenizer.decode(answer), "2")

        examples = evidence / "frozen-tokens.json"
        tokens = [tokenizer.get_bos_token_id(), *expression, *answer]
        _write(examples, [{"id": "tiny-sum", "tokens": tokens, "mask": [0] * (1 + len(expression)) + [1] * len(answer)}])
        loop = self._diagnostic(evidence / "loop.json", "loop-probe", "--model", identity,
                                "--examples", examples, "--device", "cpu", "--tolerance", "0")
        checkpoint = loop["checkpoint"]
        self.assertEqual(f"{checkpoint['stage']}:{checkpoint['tag']}:{checkpoint['step']}", identity)
        self.assertEqual(loop["checkpoint"]["meta_sha256"], record["metadata_sha256"])
        self.assertTrue(loop["two_pass_stock_parity"])
        (row,) = loop["examples"]
        self.assertEqual(row["valid_targets"], len(answer))
        self.assertEqual(row["two_pass_vs_stock_max_abs_logit_error"], 0)
        self.assertEqual(tuple(map(len, row["visit_activation_rms"])), visit_counts)
        self.assertTrue(math.isfinite(row["second_pass_delta_rms"]))
        self.assertGreater(row["second_pass_delta_rms"], 0)
        for visits, slots in zip(row["logical_visits"], (first_pass_slots, range(12)), strict=True):
            self.assertEqual([(v["slot"], v["matrix_owner"]) for v in visits],
                             [(slot, owners[slot]) for slot in slots])
            self.assertTrue(all(math.isfinite(v[k]) and v[k] >= 0 for v in visits
                                for k in ("output_rms", "residual_change_rms")))

    def _assert_treated_scorer_reload(self, model, record, tokenizer, evidence, owners):
        # The fixed scorer imports this exact loader and wraps the loaded graph
        # in MeteredLM. Exercise them without released data or a solver run.
        from scripts.evaluate import MeteredLM, load_model_spec

        config = asdict(model.config)
        self._assert_runtime(record, evidence, owners, config, tokenizer)
        reloaded, scorer_tokenizer, meta = load_model_spec(record["checkpoint_id"], torch.device("cpu"), phase="eval")
        self.assertFalse(reloaded.training)
        self.assertEqual(asdict(reloaded.config), meta["model_config"])
        self.assertEqual(meta["model_config"], config)
        tokens = [tokenizer.get_bos_token_id(), *tokenizer.encode("1+1"), *tokenizer.encode("2")]
        self.assertEqual(scorer_tokenizer.encode("1+1"), tokenizer.encode("1+1"))
        inputs = torch.tensor([tokens[:-1]])
        head_dim = reloaded.config.n_embd // reloaded.config.n_head
        freq = 1.0 / (config["rope_base"] ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        phase = torch.outer(torch.arange(inputs.size(1), dtype=torch.float32), freq)
        cos = reloaded.cos[0, :inputs.size(1), 0]
        sin = reloaded.sin[0, :inputs.size(1), 0]
        self.assertTrue(torch.equal(cos, phase.cos()))
        self.assertTrue(torch.equal(sin, phase.sin()))

        raw_projections = {}
        observed = {}

        class ForwardOperands:
            def attention(self, slot, q, k, _window):
                if slot == 0:
                    observed.update(q=q, k=k)

            def logits(self, raw, _effective):
                observed["raw"] = raw

        attn = reloaded.transformer.h[0].attn
        with (torch.inference_mode(),
              attn.c_q.register_forward_hook(lambda _, args, out: raw_projections.update(q=out)),
              attn.c_k.register_forward_hook(lambda _, args, out: raw_projections.update(k=out))):
            actual = reloaded._forward_logits(inputs, None, defaults_observer=ForwardOperands())
            self.assertTrue(torch.equal(actual, model(inputs)))
        for name, heads in (("q", reloaded.config.n_head), ("k", reloaded.config.n_kv_head)):
            left, right = raw_projections[name].view(1, inputs.size(1), heads, head_dim).chunk(2, dim=-1)
            rotated = torch.cat((left * cos[:, None] + right * sin[:, None],
                                 right * cos[:, None] - left * sin[:, None]), dim=-1)
            self.assertTrue(torch.equal(observed[name], rotated * config["qk_scale"]))
        cap = config["logit_softcap"]
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.equal(actual, cap * torch.tanh(observed["raw"] / cap)))
        self.assertFalse(torch.equal(actual, observed["raw"]))
        expected = actual.log_softmax(dim=-1).gather(-1, torch.tensor(tokens[1:]).view(1, -1, 1)).squeeze(-1)
        lm = MeteredLM(reloaded, scorer_tokenizer)
        self.assertEqual(lm.logprobs([tokens]), expected.tolist())
        self.assertEqual(lm.tokens, len(tokens) - 1)

    def test_native_sft_rejects_sequence_lengths_outside_parent_context(self):
        model = SimpleNamespace(config=SimpleNamespace(sequence_len=CONTEXT))
        for params, meta, invalid in (
            (["--max-seq-len", str(CONTEXT + 1)], {"max_seq_len": CONTEXT}, CONTEXT + 1),
            ([], {"max_seq_len": CONTEXT + 1}, CONTEXT + 1),
            (["--max-seq-len", "1"], {"max_seq_len": CONTEXT}, 1),
            ([], {"max_seq_len": 1}, 1),
            ([], {"max_seq_len": 0}, 0),
        ):
            stderr = io.StringIO()
            with (
                self.subTest(params=params, meta=meta),
                patch.dict(os.environ),
                patch.object(sys, "argv", ["chat_sft", "--device-type", "cpu", *params]),
                patch("nanochat.common.compute_init", return_value=(False, 0, 0, 1, torch.device("cpu"))),
                patch("nanochat.checkpoint_manager.load_model", return_value=(model, None, meta)),
                patch("torch.compile") as compile_model,
                patch("sys.stderr", stderr),
                self.assertRaises(SystemExit) as exit_status,
            ):
                runpy.run_module("scripts.chat_sft", run_name="__main__")
            self.assertEqual(exit_status.exception.code, 2)
            self.assertIn(f"parent model context ({CONTEXT}); got {invalid}", stderr.getvalue())
            compile_model.assert_not_called()

    def test_native_sft_rejects_adamw_warm_start_before_loading_optimizer(self):
        stderr = io.StringIO()
        with (
            patch.dict(os.environ),
            patch.object(sys, "argv", ["chat_sft", "--device-type", "cpu"]),
            patch("nanochat.common.compute_init", return_value=(False, 0, 0, 1, torch.device("cpu"))),
            patch("nanochat.checkpoint_manager.load_model", return_value=(None, None, {"matrix_optimizer": "adamw"})),
            patch("nanochat.checkpoint_manager.load_optimizer_state") as load_optimizer,
            patch("torch.compile") as compile_model,
            patch("sys.stderr", stderr),
            self.assertRaises(SystemExit) as exit_status,
        ):
            runpy.run_module("scripts.chat_sft", run_name="__main__")
        self.assertEqual(exit_status.exception.code, 2)
        self.assertIn("cannot warm-start SFT from an AdamW pretraining optimizer", stderr.getvalue())
        self.assertIn("--load-optimizer 0", stderr.getvalue())
        load_optimizer.assert_not_called()
        compile_model.assert_not_called()

    def test_c5_stock_pt_to_warm_sft(self):
        self._assert_stock_pt_to_sft(
            "shared_depth", (0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 10, 11), (*range(6), 10, 11), (4, 8),
            model_context=2 * CONTEXT,
        )

    def test_c9_stock_pt_to_warm_sft(self):
        self._assert_stock_pt_to_sft("full_depth_cycle", tuple(range(6)) * 2, range(6), (6, 12))

    def test_treatment_persists_from_stock_pt_through_warm_sft_and_fixed_scorer_reload(self):
        self._assert_stock_pt_to_sft(
            None, tuple(range(12)),
            model_treatment=dict(rope_base=10000.0, qk_norm=False, qk_scale=0.85,
                                 attn_output_init_std=0.0, mlp_output_init_std=0.005, logit_softcap=3.0),
        )

    def test_adamw_pt_to_fresh_sft(self):
        self._assert_stock_pt_to_sft(None, tuple(range(12)), matrix_optimizer="adamw")

    def test_scheduled_pt_interior_is_saved_without_an_extra_consumed_seal(self):
        with TemporaryDirectory(prefix="nanochat-pt-interior-") as tmp:
            root = Path(tmp).resolve()
            base, evidence = root / "cache", root / "evidence"
            evidence.mkdir()
            with patch.dict(os.environ, ENV | {"NANOCHAT_BASE_DIR": str(base), "XDG_CACHE_HOME": str(root / "xdg")}):
                tokenizer, pins = _fixture(base)
                plan = _plan(base, evidence, tokenizer.get_vocab_size(), pins, None,
                             matrix_optimizer="muon", save_every=1)
                stage = plan["stages"][0]
                plan["stages"] = [stage]
                (terminal,) = experiment._train_action(plan, {"sft": {"recipe": "locked-aliases"}},
                                                       experiment.ROOT, experiment._environment(plan), base, evidence, {})
                files = base / "base_checkpoints" / PT_TAG
                self.assertTrue((files / "model_000001.pt").is_file())
                meta = _read(files / "meta_000001.json")
                self.assertEqual((meta["step"], meta["user_config"]["num_iterations"]), (1, PT_STEPS))
                self.assertEqual(meta["compute_ledger"]["train_flops"], stage["flops"] // PT_STEPS)
                self.assertEqual(terminal["lineage_flops"], stage["flops"])
                self.assertEqual(terminal["checkpoint_id"], f"base:{PT_TAG}:{PT_STEPS}")
                consumed = list((evidence / "base-consumed").glob("*.json"))
                self.assertEqual([path.name for path in consumed], [f"consumed_base_{PT_STEPS:06d}_rank0.json"])
                receipt = _read(consumed[0])
                self.assertEqual((receipt["start_step"], receipt["completed_step"]), (0, PT_STEPS))
                self.assertEqual(len(receipt["batch_digests"]), PT_STEPS * ACCUMULATION)
                self.assertEqual(receipt["checkpoint_meta_sha256"], terminal["metadata_sha256"])

    def _assert_native_gradient_telemetry(self, plan, pt_model, sft_model):
        stages = zip(plan["stages"], ("base_train", "sft"), (PT_TAG, SFT_TAG), (pt_model, sft_model), strict=True)
        for stage, kind, tag, model in stages:
            with self.subTest(native_stage=kind):
                path = Path(stage["user_config"]["telemetry"])
                (row,) = map(json.loads, path.read_text(encoding="utf-8").splitlines())
                self.assertEqual((row["record_type"], row["stage"], row["run_id"], row["checkpoint_tag"]),
                                 ("step", kind, RUN_ID, tag))
                self.assertEqual((row["loop_index"], row["accumulation"], row["completed_updates_since_launch"]),
                                 (0, ACCUMULATION, 1))
                self.assertEqual(row["optimizer_call_state"], "executed")
                self.assertGreater(row["valid_targets"], 0)
                gradients = row["rank_zero_named_gradients"]
                self.assertEqual([g["name"] for g in gradients], list(GRADIENT_NAMES))
                for sample in gradients:
                    param = model.get_parameter(sample["name"])
                    self.assertEqual((sample["shape"], sample["elements"]), (list(param.shape), param.numel()))
                    self.assertFalse(sample["grad_absent"])
                    self.assertEqual(sample["grad_nonfinite_elements"], 0)
                    norm = sample["rank_local_pre_reduce_grad_l2"]
                    self.assertTrue(math.isfinite(norm))
                    # At scratch PT the zero attention output map blocks Q's gradient,
                    # not its own gradient or the active SwiGLU branch's input gradient.
                    # The warm SFT model inherits PT's trained map, so Q is now active.
                    if kind == "base_train" and sample["name"] == GRADIENT_NAMES[0]:
                        self.assertEqual(norm, 0.0)
                        self.assertEqual(sample["grad_zero_elements"], param.numel())
                    else:
                        self.assertGreater(norm, 0.0)
                        self.assertLess(sample["grad_zero_elements"], param.numel())

    def _assert_stock_pt_to_sft(self, topology, owners, first_pass_slots=None, visit_counts=None, *,
                                matrix_optimizer="muon", model_context=CONTEXT, model_treatment=None):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        with TemporaryDirectory(prefix="nanochat-training-chain-") as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp).resolve()
            base, evidence = root / "cache", root / "evidence"
            evidence.mkdir()
            with (patch.dict(os.environ, ENV | {"NANOCHAT_BASE_DIR": str(base), "XDG_CACHE_HOME": str(root / "xdg")}),
                  patch("nanochat.common.COMPUTE_DTYPE", torch.float32),
                  patch("nanochat.gpt.COMPUTE_DTYPE", torch.float32),
                  patch("nanochat.engine.COMPUTE_DTYPE", torch.float32),
                  patch("nanochat.flash_attention.USE_FA3", False)):
                tokenizer, pins = _fixture(base)
                plan = _plan(base, evidence, tokenizer.get_vocab_size(), pins, topology,
                             matrix_optimizer=matrix_optimizer, model_context=model_context, model_treatment=model_treatment)
                env = experiment._environment(plan)
                # A real launch must reject the fixture's lock.
                with self.assertRaisesRegex(ValueError, "active focused recipe lock"):
                    experiment.resolve(dict(schema_version=1, run_id=RUN_ID, action="prepare", workers=1, prepare_rl=False,
                                            cache_dir=str(base), evidence_dir=str(evidence),
                                            lock_sha256=_digest(Path(plan["stages"][0]["user_config"]["mixture"]))),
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
                warm = matrix_optimizer == "muon"
                self.assertEqual(sft["warm_start"], {"requested": warm, "rank_zero_reported_load": warm})
                pt_stage, sft_stage = plan["stages"]
                pt_model, pt_meta, pt_path, pt_groups, pt_updates = self._restore(pt, pt_stage, plan, base, owners)
                model, sft_meta, sft_path, groups, updates = self._restore(sft, sft_stage, plan, base, owners)
                self.assertEqual((pt_meta["max_seq_len"], sft_meta["max_seq_len"]), (model_context, CONTEXT))
                self.assertEqual(pt_meta["user_config"]["seed"], SEED)
                self.assertEqual(sft_meta["compute_ledger"]["stages"][:-1], pt_meta["compute_ledger"]["stages"])
                self.assertEqual(sft_meta["compute_ledger"]["stages"][-1]["parent"], pt["checkpoint_id"])
                self.assertEqual(pt_meta["compute_ledger"]["train_flops"], pt["lineage_flops"])
                self.assertEqual(sft_meta["compute_ledger"]["train_flops"], sft["lineage_flops"])
                self.assertEqual((pt["lineage_flops"], sft["lineage_flops"]),
                                 (pt_stage["flops"], pt_stage["flops"] + sft_stage["flops"]))
                self.assertEqual((pt_updates, updates), (PT_STEPS, (PT_STEPS if warm else 0) + SFT_STEPS))
                self.assertFalse(torch.equal(model.lm_head.weight, pt_model.lm_head.weight))
                if warm:
                    self.assertEqual(groups, pt_groups)
                    self._assert_replay(pt_stage, pt, pt_path, evidence, model_context)
                    self._assert_replay(sft_stage, sft, sft_path, evidence, CONTEXT)
                    if model_treatment:
                        self.assertEqual({key: plan["model_config"][key] for key in model_treatment}, model_treatment)
                        self._assert_native_gradient_telemetry(plan, pt_model, model)
                        self._assert_treated_scorer_reload(model, sft, tokenizer, evidence, owners)
                    else:
                        self._assert_inference(sft, tokenizer, evidence, owners, first_pass_slots, visit_counts,
                                               plan["model_config"])
                else:
                    self.assertTrue(any(kind == "muon" for kind, _ in groups))
