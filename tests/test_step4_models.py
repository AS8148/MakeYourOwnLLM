import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from nanochat.checkpoint_manager import build_model as load_checkpoint_model, load_checkpoint, save_checkpoint
from nanochat.common import COMPUTE_DTYPE
from nanochat.engine import Engine, KVCache
from nanochat.fp8 import convert_to_float8_training
from nanochat.gpt import (
    GPT,
    GPTConfig,
    MODEL_ARCHITECTURE_DEFAULTS,
    add_model_architecture_arguments,
    build_model_config,
    model_architecture_argv,
)
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS
from scripts.diagnostics import probes
from scripts.diagnostics.runtime import _run as runtime_command, probe_model
from scripts.plan_budget import cost, training_flags


TINY = dict(depth=12, aspect_ratio=4, head_dim=8, max_seq_len=8)
IDS = torch.tensor([[1, 3, 14, 31, 28, 47, 9, 7]])
SOURCES = (0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 10, 11)
ATTN_PROJECTIONS = ("attn.c_q.weight", "attn.c_k.weight", "attn.c_v.weight", "attn.c_proj.weight")
MLP_PROJECTIONS = ("mlp.c_fc.weight", "mlp.c_proj.weight")


def make_model(cfg, *, active=False):
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device="cpu")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(583)
        model.init_weights()
        if active:
            # The fresh zero projections and zero smear would hide wiring bugs.
            model.smear_lambda.fill_(0.8)
            for layer in model.transformer.h:
                if layer.mlp is not None:
                    for projection in (layer.attn.c_proj, layer.mlp.c_proj):
                        projection.weight.normal_(std=0.25 / cfg.n_embd**0.5)
    return model


def make_cache(cfg, rows=1, *, ragged=False):
    cache = KVCache(rows, cfg.n_kv_head, cfg.sequence_len, cfg.n_embd // cfg.n_head,
                    cfg.n_layer, device="cpu", dtype=COMPUTE_DTYPE, ragged=ragged)
    cache.k_cache.fill_(12)
    cache.v_cache.fill_(-12)
    return cache


def logits_close(actual, expected):
    if COMPUTE_DTYPE == torch.float32:
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=2e-5)
    else:
        torch.testing.assert_close(actual, expected, atol=3e-4, rtol=1e-2)


def make_tokenizer():
    return RustBPETokenizer.train_from_iterator(["a synthetic tokenizer fixture"], 256 + len(SPECIAL_TOKENS))


class CandidateModelsTest(unittest.TestCase):
    def setUp(self):
        backend = patch("nanochat.flash_attention.USE_FA3", False)
        backend.start()
        self.addCleanup(backend.stop)

    def test_stock_defaults_keys_and_course_counts(self):
        self.assertEqual(GPTConfig().window_pattern, "SSSL")
        self.assertEqual(build_model_config().window_pattern, "L")
        self.assertEqual(build_model_config().mlp_type, "relu2")
        self.assertFalse(build_model_config().shared_depth)
        self.assertFalse(build_model_config().mid_depth_read)
        arms = [
            ({}, 286261730, 110100936, 110100936, 773851824),
            ({"depth": 16, "aspect_ratio": 40}, 288358938, 99615224, 99615224, 723520464),
            ({"depth": 8, "aspect_ratio": 112}, 253231482, 106430824, 106430824, 726665328),
            ({"n_kv_head": 2}, 176160962, 100663464, 100663464, 717226992),
            ({"mlp_type": "swiglu"}, 286261730, 110100936, 110100936, 773851824),
            ({"shared_depth": True}, 257950178, 81789384, 110100936, 773851824),
            ({"mid_depth_read": True}, 286262498, 110101704, 110101704, 773856432),
        ]
        with torch.device("meta"):
            for spec, total, stored, active, flops in arms:
                with self.subTest(spec=spec):
                    model = GPT(build_model_config(**spec))
                    self.assertEqual(model.num_scaling_params()["total"], total)
                    self.assertEqual(model.num_stored_matmul_params(), stored)
                    self.assertEqual(model.num_matmul_params(), active)
                    self.assertEqual(model.estimate_flops(), flops)
            stock = GPT(build_model_config())
        state_keys = {"resid_lambdas", "x0_lambdas", "backout_lambda", "smear_lambda", "smear_gate.weight",
                      "transformer.wte.weight", "lm_head.weight"}
        for i in range(12):
            state_keys.update(f"transformer.h.{i}.{name}" for name in ATTN_PROJECTIONS + MLP_PROJECTIONS)
            if i % 2:
                state_keys.update((f"transformer.h.{i}.attn.ve_gate.weight", f"value_embeds.{i}.weight"))
        self.assertEqual(set(stock.state_dict()), state_keys)
        self.assertIsNone(stock.diagnostic_loop_logits)

    def test_shared_architecture_cli_and_plan_price_the_same_graph(self):
        spec = {**TINY, "n_kv_head": 2, "mlp_type": "swiglu", "shared_depth": True, "mid_depth_read": True}
        parser = argparse.ArgumentParser()
        add_model_architecture_arguments(parser)
        argv = model_architecture_argv(**spec)
        parsed = parser.parse_args(argv)
        self.assertIn("--mid-depth-read", argv)
        self.assertEqual(build_model_config(**vars(parsed)), build_model_config(**spec))
        self.assertEqual(set(vars(parsed)), set(MODEL_ARCHITECTURE_DEFAULTS))
        plan = {"models": {"toy": spec}, "train": [{"model": "toy", "steps": 2, "batch_size": 3, "seed": 17}]}
        report = cost(plan)
        graph = report["models"]["toy"]
        self.assertEqual(graph.config, build_model_config(**spec))
        self.assertEqual(report["total"], graph.estimate_flops() * 48)
        command = training_flags(plan, report)[0][1]
        self.assertIn(" ".join(argv), command)
        self.assertIn("--num-iterations 2 --batch-size 3 --seed 17", command)
        with self.assertRaisesRegex(ValueError, "divisor"):
            build_model_config(**TINY, n_kv_head=4)
        with self.assertRaisesRegex(ValueError, "12 logical slots"):
            build_model_config(depth=10, shared_depth=True)
        with self.assertRaisesRegex(ValueError, "divisible by 3"):
            build_model_config(**{**TINY, "aspect_ratio": 5}, mlp_type="swiglu")
        with self.assertRaisesRegex(ValueError, "penultimate slot"):
            build_model_config(depth=4, mid_depth_read=True)
        self.assertTrue(build_model_config(depth=5, mid_depth_read=True).mid_depth_read)

    def test_native_candidate_graph_shapes_and_executed_math(self):
        for spec in ({"n_kv_head": 2}, {"mlp_type": "swiglu"}, {"shared_depth": True}, {"mid_depth_read": True}):
            with self.subTest(spec=spec), sdpa_kernel(SDPBackend.MATH):
                cfg = build_model_config(**TINY, **spec, vocab_size=63)
                model = make_model(cfg, active=True)
                first = model.transformer.h[0]
                d = cfg.n_embd
                kv = cfg.n_kv_head * TINY["head_dim"]
                self.assertEqual(first.attn.c_q.weight.shape, (d, d))
                self.assertEqual(first.attn.c_k.weight.shape, (kv, d))
                self.assertEqual(first.attn.c_v.weight.shape, (kv, d))
                self.assertEqual(model.value_embeds["1"].weight.shape, (64, kv))
                self.assertEqual(model.transformer.h[1].attn.ve_gate.weight.shape, (cfg.n_kv_head, 12))
                self.assertEqual(model.kv_bytes_per_token(), 2 * cfg.n_layer * kv * COMPUTE_DTYPE.itemsize)
                if cfg.mlp_type == "swiglu":
                    gate, up, down = first.mlp.c_gate, first.mlp.c_fc, first.mlp.c_proj
                    self.assertEqual(gate.weight.shape, (128, d))
                    self.assertEqual(up.weight.shape, (128, d))
                    self.assertEqual(down.weight.shape, (d, 128))
                    self.assertFalse(torch.equal(gate.weight, up.weight))
                # For this all-L shape the math backend uses dense attention,
                # while smear has no GEMM on the first position of a fresh row.
                with FlopCounterMode(display=False) as counter:
                    loss = model(IDS, IDS.roll(-1, dims=1))
                    loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual(counter.get_total_flops(), model.estimate_flops() * IDS.size(1) - 6 * 24)
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(parameter.grad.isfinite().all())
                if cfg.mlp_type == "swiglu":
                    self.assertGreater(first.mlp.c_gate.weight.grad.abs().max(), 0)
                t = IDS.size(1)
                cache = make_cache(cfg)
                with torch.inference_mode():
                    with FlopCounterMode(display=False) as prefill:
                        model(IDS)
                    model(IDS[:, :-1], kv_cache=cache)
                    with FlopCounterMode(display=False) as decode:
                        model(IDS[:, -1:], kv_cache=cache)
                # Prefill's math kernel computes the upper triangular pairs;
                # the official estimate correctly prices the causal positions.
                self.assertEqual(prefill.get_total_flops(),
                                 model.estimate_prefill_flops(t) + 2 * cfg.n_layer * d * t * (t - 1) - 2 * 24)
                self.assertEqual(decode.get_total_flops(), model.estimate_decode_flops(t))

    def test_shared_gradients_are_sum_of_independent_visits(self):
        cfg = build_model_config(**TINY, vocab_size=64, shared_depth=True)
        # BF16 eager casts must accumulate independent visit gradients into FP32,
        # rather than adding the two local BF16 gradients before converting.
        with patch("nanochat.gpt.COMPUTE_DTYPE", torch.bfloat16), sdpa_kernel(SDPBackend.MATH):
            shared = make_model(cfg, active=True)
            separate = make_model(replace(cfg, shared_depth=False), active=True)
            source_state = shared.state_dict()
            untied_state = source_state.copy()
            for logical, source in enumerate(SOURCES):
                if logical != source:
                    for suffix in ATTN_PROJECTIONS + MLP_PROJECTIONS:
                        untied_state[f"transformer.h.{logical}.{suffix}"] = source_state[f"transformer.h.{source}.{suffix}"]
            separate.load_state_dict(untied_state, strict=True)
            targets = IDS.roll(-1, dims=1)
            actual_loss, expected_loss = shared(IDS, targets), separate(IDS, targets)
            torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
            actual_loss.backward()
            expected_loss.backward()
        shared_parameters = dict(shared.named_parameters())
        separate_parameters = dict(separate.named_parameters())
        self.assertEqual(shared.block_sources, SOURCES)
        self.assertEqual(len(shared.state_dict()), len(separate.state_dict()) - 4 * 6)
        for owner in range(2, 6):
            for suffix in ATTN_PROJECTIONS + MLP_PROJECTIONS:
                first = f"transformer.h.{owner}.{suffix}"
                second = f"transformer.h.{owner + 4}.{suffix}"
                self.assertNotIn(second, source_state)
                a, b = separate_parameters[first].grad, separate_parameters[second].grad
                self.assertEqual(a.dtype, torch.float32)
                self.assertGreater(a.abs().max(), 0)
                self.assertGreater(b.abs().max(), 0)
                torch.testing.assert_close(shared_parameters[first].grad, a + b, rtol=0, atol=0)
        for first, second in ((3, 7), (5, 9)):
            self.assertIsNot(shared.transformer.h[first].attn.ve_gate.weight, shared.transformer.h[second].attn.ve_gate.weight)
            self.assertIsNot(shared.value_embeds[str(first)].weight, shared.value_embeds[str(second)].weight)
        optimizer = shared.setup_optimizer()
        owned = [id(p) for group in optimizer.param_groups for p in group["params"]]
        self.assertCountEqual(owned, map(id, shared.parameters()))
        estimate = shared.estimate_flops()
        names = list(shared.state_dict())
        convert_to_float8_training(shared, module_filter_fn=lambda module, _: isinstance(module, nn.Linear))
        self.assertEqual(shared.estimate_flops(), estimate)
        self.assertEqual(list(shared.state_dict()), names)
        self.assertEqual([id(p) for p in shared.parameters()], list(map(id, shared_parameters.values())))

    def test_aot_compiled_shared_gradients_match_eager(self):
        cfg = build_model_config(depth=12, aspect_ratio=2, head_dim=8, max_seq_len=3,
                                 vocab_size=64, shared_depth=True)
        ids = IDS[:, :3]
        with sdpa_kernel(SDPBackend.MATH):
            model = make_model(cfg, active=True)
            parameters = tuple(model.parameters())
            eager = model(ids, ids.roll(-1, dims=1))
            eager_grads = torch.autograd.grad(eager, parameters)
            compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
            result = compiled(ids, ids.roll(-1, dims=1))
            actual_grads = torch.autograd.grad(result, parameters)
        torch.testing.assert_close(result, eager)
        for actual, expected in zip(actual_grads, eager_grads):
            torch.testing.assert_close(actual, expected)

    def test_mid_depth_read_identity_exact_formula_and_strict_reload(self):
        tokenizer = make_tokenizer()
        cfg = build_model_config(**TINY, vocab_size=tokenizer.get_vocab_size(), mid_depth_read=True)
        stock_cfg = replace(cfg, mid_depth_read=False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            GPT(stock_cfg)
            stock_rng = torch.get_rng_state()
            torch.manual_seed(19)
            GPT(cfg)
            self.assertTrue(torch.equal(stock_rng, torch.get_rng_state()))

        with sdpa_kernel(SDPBackend.MATH):
            stock = make_model(stock_cfg, active=True).eval()
            reader = make_model(cfg, active=True).eval()
            for name, weight in stock.state_dict().items():
                torch.testing.assert_close(reader.state_dict()[name], weight, rtol=0, atol=0)
            self.assertEqual(set(reader.state_dict()) - set(stock.state_dict()), {"mid_depth_gate.weight"})
            self.assertTrue(torch.equal(reader.mid_depth_gate.weight, torch.zeros_like(reader.mid_depth_gate.weight)))
            with torch.no_grad():
                stock_logits = stock(IDS)
                self.assertTrue(torch.equal(reader(IDS).view(torch.int32), stock_logits.view(torch.int32)))
            loss = reader(IDS, IDS.roll(-1, dims=1))
            grad, = torch.autograd.grad(loss, [reader.mid_depth_gate.weight])
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(grad.abs().max().item(), 0.0)

            with torch.no_grad():
                reader.mid_depth_gate.weight.copy_(torch.linspace(-6, 6, cfg.n_embd).view(1, -1))
                midpoint = []

                def inject_reference(_block, args):
                    x = args[0]
                    b, = midpoint
                    score = nn.functional.linear(b - x, reader.mid_depth_gate.weight.to(dtype=x.dtype)) / cfg.n_embd**0.5
                    return (x + (0.2 * score.tanh()) * b, *args[1:])

                with stock.transformer.h[6].register_forward_hook(lambda _m, _args, out: midpoint.append(out)), \
                        stock.transformer.h[10].register_forward_pre_hook(inject_reference):
                    logits_close(reader(IDS), stock(IDS))
                active_logits = reader(IDS)
                self.assertGreater((active_logits - stock_logits).abs().max().item(), 1e-5)
                self.assertTrue(active_logits.isfinite().all())

            d = cfg.n_embd
            self.assertEqual(reader.num_scaling_params()["total"] - stock.num_scaling_params()["total"], d)
            self.assertEqual(reader.num_stored_matmul_params() - stock.num_stored_matmul_params(), d)
            self.assertEqual(reader.num_matmul_params() - stock.num_matmul_params(), d)
            self.assertEqual(reader.estimate_flops() - stock.estimate_flops(), 6 * d)
            self.assertEqual(reader.estimate_decode_flops(6) - stock.estimate_decode_flops(6), 2 * d)
            self.assertEqual(reader.estimate_prefill_flops(6) - stock.estimate_prefill_flops(6), 12 * d)
            self.assertEqual(reader.kv_bytes_per_token(), stock.kv_bytes_per_token())

            with TemporaryDirectory() as tmp:
                tokenizer_dir = Path(tmp) / "tokenizer"
                tokenizer.save(tokenizer_dir)
                save_checkpoint(tmp, 1, reader.state_dict(), reader.setup_optimizer().state_dict(),
                                {"step": 1, "model_config": asdict(cfg)})
                restored, _, _ = load_checkpoint_model(tmp, 1, torch.device("cpu"), "eval", tokenizer_dir=tokenizer_dir)
                _, optimizer_state, _ = load_checkpoint(tmp, 1, torch.device("cpu"), load_optimizer=True)
                optimizer = restored.setup_optimizer()
                optimizer.load_state_dict(optimizer_state)
                owners = [group["kind"] for group in optimizer.param_groups for p in group["params"]
                          if p is restored.mid_depth_gate.weight]
                self.assertEqual(owners, ["adamw"])
                self.assertEqual(restored.config, cfg)
                self.assertEqual(restored.estimate_flops(), reader.estimate_flops())
                with torch.no_grad():
                    torch.testing.assert_close(restored(IDS), active_logits, rtol=0, atol=0)

            report = probe_model(restored, length=cfg.sequence_len)
            self.assertEqual(report["status"], "partial", report)  # no Engine/tokenizer claims here
            self.assertTrue(all(check["ok"] for check in report["parity"]["ordinary"].values()))
            self.assertTrue(all(row["checks"]["logits"]["ok"] for row in report["parity"]["ragged"]))
            for phase in report["counts"].values():
                projection, = [p for p in phase["projections"] if p["module"] == "mid_depth_gate"]
                self.assertEqual(projection["weight_shape"], [1, d])
                telemetry = projection["mid_depth_read"]
                self.assertEqual(telemetry["slot"], cfg.n_layer - 2)
                self.assertGreaterEqual(telemetry["normalized_score_rms"], 0)
                self.assertGreaterEqual(telemetry["coefficient_rms"], 0)
                self.assertLessEqual(telemetry["coefficient_rms"], 0.201)
                self.assertTrue(0 <= telemetry["saturated_fraction_at_abs_tanh_0_95"] <= 1)
            prefill = next(p["mid_depth_read"] for p in report["counts"]["prefill"]["projections"]
                           if p["module"] == "mid_depth_gate")
            self.assertGreater(prefill["coefficient_rms"], 0)

    @torch.inference_mode()
    def test_shared_cache_single_chunk_ragged_and_fixed_engine(self):
        tokenizer = make_tokenizer()
        cfg = build_model_config(**TINY, vocab_size=tokenizer.get_vocab_size(), shared_depth=True, n_kv_head=2)
        model = make_model(cfg, active=True).eval()
        # Keep this synthetic Engine check on ordinary tokens, not special tools.
        model.lm_head.weight[256:].zero_()
        with sdpa_kernel(SDPBackend.MATH):
            full = model(IDS)
            cache = make_cache(cfg)
            for i in range(IDS.size(1)):
                step = model(IDS[:, i:i + 1], kv_cache=cache)
                logits_close(step, full[:, i:i + 1])
                self.assertEqual(cache.get_pos(), i + 1)
            for i in range(2, 6):
                self.assertFalse(torch.equal(cache.k_cache[i], cache.k_cache[i + 4]))
                self.assertFalse(torch.equal(cache.v_cache[i], cache.v_cache[i + 4]))
            cache.reset()
            logits_close(model(IDS[:, :2], kv_cache=cache), full[:, :2])
            logits_close(model(IDS[:, 2:5], kv_cache=cache), full[:, 2:5])
            self.assertEqual(cache.get_pos(), 5)

            ragged = make_cache(cfg, rows=2, ragged=True)
            prompts = [[1], [15, 19, 22, 27]]
            tail = [[4, 6], [30, 9]]
            for i, prompt in enumerate(prompts):
                prefix = make_cache(cfg)
                model(torch.tensor([prompt]), kv_cache=prefix)
                ragged.prefill_rows(prefix, i, i + 1)
            for i in range(2):
                actual = model(torch.tensor([[row[i]] for row in tail]), kv_cache=ragged)
                for row, prompt in enumerate(prompts):
                    expected = model(torch.tensor([prompt + tail[row][:i + 1]]))
                    logits_close(actual[row:row + 1], expected[:, -1:])
                self.assertEqual(ragged.cache_seqlens.tolist(), [2 + i, 5 + i])

            engine = Engine(model, tokenizer)
            prompts = [[1, 3], [15, 19, 22, 27]]
            expected = []
            for prompt, count in zip(prompts, (3, 2)):
                tokens = prompt.copy()
                for _ in range(count):
                    token = model(torch.tensor([tokens]))[0, -1].argmax().item()
                    self.assertLess(token, 256)
                    tokens.append(token)
                expected.append([tokens[len(prompt):]])
            actual, steps = engine.generate_multi(prompts, max_tokens=[3, 2], temperature=0.0)
            self.assertEqual(actual, expected)
            self.assertEqual(steps, [3, 2])

    def test_fixed_loader_old_and_new_configs_and_loop_has_no_leaked_state(self):
        tokenizer = make_tokenizer()
        live = build_model_config(**TINY, vocab_size=tokenizer.get_vocab_size())
        with TemporaryDirectory() as tmp, sdpa_kernel(SDPBackend.MATH):
            root = Path(tmp)
            tokenizer_dir = root / "tokenizer"
            tokenizer.save(tokenizer_dir)
            for cfg in (live, replace(live, shared_depth=True, n_kv_head=2, mlp_type="swiglu")):
                with self.subTest(cfg=cfg):
                    model = make_model(cfg, active=True).eval()
                    raw = asdict(cfg)
                    state = model.state_dict()
                    if not cfg.shared_depth:
                        for key in ("mlp_type", "shared_depth", "mid_depth_read", "window_pattern"):
                            raw.pop(key)
                        state = {f"_orig_mod.{key}": value for key, value in state.items()}
                    tag = "shared" if cfg.shared_depth else "stock"
                    checkpoint = root / "base_checkpoints" / tag
                    save_checkpoint(checkpoint, 1, state, None, {"step": 1, "model_config": raw})
                    restored, _, _ = load_checkpoint_model(checkpoint, 1, torch.device("cpu"), "eval", tokenizer_dir=tokenizer_dir)
                    self.assertEqual(restored.config, cfg)
                    self.assertEqual(set(restored.state_dict()), set(model.state_dict()))
                    baseline = model(IDS)
                    torch.testing.assert_close(restored(IDS), baseline, rtol=0, atol=0)
                    if not cfg.shared_depth:
                        self.assertIsNone(restored.diagnostic_loop_logits)
                        args = argparse.Namespace(checkpoint="base:stock:1", device="cpu", tokenizer_dir=None, length=4,
                                                  tolerance=0.05, seed=42, run_id="synthetic")
                        with patch.dict("os.environ", {"NANOCHAT_BASE_DIR": tmp}), \
                                patch("scripts.diagnostics.runtime.source_revision", return_value="synthetic"):
                            result = runtime_command(args)
                            self.assertNotEqual(result["status"], "failed", result)
                            self.assertEqual(result["model"]["config"], asdict(cfg))
                            meta_file = checkpoint / "meta_000001.json"
                            meta_file.write_text(json.dumps({"step": 1, "model_config": {**raw, "unknown": True}}))
                            with self.assertRaisesRegex(ValueError, "checkpoint step/config"):
                                runtime_command(args)
                        continue
                    self.assertEqual(restored.block_sources, SOURCES)
                    self.assertIsNone(restored.transformer.h[6].mlp)
                    calls = []
                    with patch("nanochat.gpt._rms", side_effect=AssertionError("unrequested metrics")), \
                            restored.transformer.h[2].attn.c_q.register_forward_hook(lambda *_: calls.append(2)):
                        one = restored.diagnostic_loop_logits(IDS, passes=1)
                        self.assertEqual(calls, [2])
                        calls.clear()
                        two = restored.diagnostic_loop_logits(IDS, passes=2)
                        self.assertEqual(calls, [2, 2])
                    self.assertGreater((one - two).abs().max(), 1e-5)
                    torch.testing.assert_close(two, baseline, rtol=0, atol=0)
                    with self.assertRaisesRegex(ValueError, "one or two"):
                        restored.diagnostic_loop_logits(IDS, passes=3)
                    captures = {}
                    with ExitStack() as hooks, torch.no_grad():
                        for slot in (1, 2, 5, 9):
                            hooks.enter_context(restored.transformer.h[slot].register_forward_hook(
                                lambda _m, _args, out, slot=slot: captures.__setitem__(slot, out.float())))
                        torch.testing.assert_close(restored(IDS), baseline, rtol=0, atol=0)

                    examples_path = root / "frozen.json"
                    examples_path.write_text(json.dumps([
                        {"id": "synthetic", "tokens": [*IDS[0].tolist(), 50], "mask": [0] + [1] * IDS.numel()},
                    ]))
                    args = argparse.Namespace(model="base:shared:1", examples=examples_path, device="cpu",
                                              tolerance=1e-6, run_id="synthetic")
                    with patch.dict("os.environ", {"NANOCHAT_BASE_DIR": tmp, "DIAGNOSTICS_SOURCE_REVISION": "synthetic"}):
                        receipt = probes._loop_command(args)
                    self.assertEqual(receipt["status"], "ok")
                    self.assertTrue(receipt["two_pass_stock_parity"])
                    self.assertEqual(receipt["checkpoint"]["tag"], "shared")
                    self.assertTrue(any("backout source" in note for note in receipt["notes"]))
                    row, = receipt["examples"]
                    one_visit, two_visit = row["logical_visits"]
                    self.assertEqual([(visit["slot"], visit["matrix_owner"]) for visit in one_visit],
                                     [(i, i) for i in (*range(6), 10, 11)])
                    self.assertEqual([(visit["slot"], visit["matrix_owner"]) for visit in two_visit],
                                     list(enumerate(SOURCES)))
                    self.assertEqual([len(a) for a in row["visit_activation_rms"]], [4, 8])
                    self.assertAlmostEqual(two_visit[2]["output_rms"], captures[2].square().mean().sqrt().item(), places=5)
                    self.assertAlmostEqual(two_visit[2]["residual_change_rms"],
                                           (captures[2] - captures[1]).square().mean().sqrt().item(), places=5)
                    cycle_delta = (captures[9] - captures[5]).square().mean().sqrt().item()
                    self.assertGreater(cycle_delta, 0)
                    self.assertAlmostEqual(row["second_pass_delta_rms"], cycle_delta, places=5)
                    self.assertFalse(restored.training)
