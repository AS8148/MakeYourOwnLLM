import argparse
import json
import unittest
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from nanochat import optim, rl
from nanochat.checkpoint_manager import build_model as load_checkpoint_model
from nanochat.checkpoint_manager import load_checkpoint, save_checkpoint
from nanochat.common import COMPUTE_DTYPE
from nanochat.engine import Engine, KVCache
from nanochat.fp8 import convert_to_float8_training
from nanochat.gpt import (
    GPT,
    MODEL_ARCHITECTURE_DEFAULTS,
    GPTConfig,
    SortedMoESwiGLU,
    add_model_architecture_arguments,
    build_model_config,
    has_ve,
    model_architecture_argv,
)
from nanochat.tokenizer import SPECIAL_TOKENS, RustBPETokenizer
from scripts.diagnostics import decision, probes
from scripts.diagnostics.runtime import (
    MODEL_TREATMENT_FIELDS,
    MODEL_UPGRADE_FIELDS,
    _checkpoint_model_config,
    probe_model,
    provision_model,
    sha256_file,
)
from scripts.diagnostics.runtime import (
    _run as runtime_command,
)
from scripts.plan_budget import cost, training_flags

TINY = {"depth": 12, "aspect_ratio": 4, "head_dim": 8, "max_seq_len": 8}
IDS = torch.tensor([[1, 3, 14, 31, 28, 47, 9, 7]])
SOURCES = (0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 10, 11)
FULL_CYCLE_SOURCES = (0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5)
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
                    layer.attn.c_proj.weight.normal_(std=0.25 / cfg.n_embd**0.5)
                    if isinstance(layer.mlp, SortedMoESwiGLU):
                        if layer.mlp.shared is not None:
                            layer.mlp.shared.c_proj.weight.normal_(std=0.25 / cfg.n_embd**0.5)
                        for expert in layer.mlp.experts:
                            expert.c_proj.weight.normal_(std=0.25 / cfg.n_embd**0.5)
                    else:
                        layer.mlp.c_proj.weight.normal_(std=0.25 / cfg.n_embd**0.5)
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
        defaults = build_model_config()
        self.assertEqual(defaults.window_pattern, "L")
        self.assertEqual(defaults.mlp_type, "relu2")
        self.assertFalse(defaults.shared_depth)
        self.assertFalse(defaults.mid_depth_read)
        self.assertFalse(defaults.full_depth_cycle)
        self.assertEqual(defaults.laplacian_heads, 0)
        arms = [
            ({}, 286261730, 110100936, 110100936, 773851824),
            ({"depth": 16, "aspect_ratio": 40}, 288358938, 99615224, 99615224, 723520464),
            ({"depth": 8, "aspect_ratio": 112}, 253231482, 106430824, 106430824, 726665328),
            ({"n_kv_head": 2}, 176160962, 100663464, 100663464, 717226992),
            ({"mlp_type": "swiglu"}, 286261730, 110100936, 110100936, 773851824),
            ({"shared_depth": True}, 257950178, 81789384, 110100936, 773851824),
            ({"mid_depth_read": True}, 286262498, 110101704, 110101704, 773856432),
            ({"full_depth_cycle": True}, 243794402, 67633608, 110100936, 773851824),
            ({"laplacian_heads": 3}, 286261730, 110100936, 110100936, 773851824),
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
        plan = {"models": {"toy": spec}, "train": [
            {"model": "toy", "steps": 2, "batch_size": 3, "seed": 17},
            {"model": "toy", "steps": 1, "batch_size": 3},
        ]}
        report = cost(plan)
        graph = report["models"]["toy"]
        self.assertEqual(graph.config, build_model_config(**spec))
        self.assertEqual(report["total"], graph.estimate_flops() * 72)
        first, continuation = training_flags(plan, report)
        self.assertEqual(
            first[1], f"python -m scripts.base_train {' '.join(argv)} --num-iterations 2 --batch-size 3 --seed 17",
        )
        self.assertEqual(
            continuation[1],
            "python -m scripts.base_train --init-from <tag of the previous stage> --num-iterations 1 --batch-size 3",
        )
        with self.assertRaisesRegex(ValueError, "divisor"):
            build_model_config(**TINY, n_kv_head=4)
        with self.assertRaisesRegex(ValueError, "12 logical slots"):
            build_model_config(depth=10, shared_depth=True)
        # Upgrade #2: SwiGLU now uses 64-aligned hidden width and accepts non-multiple-of-3 d_model.
        non_mult3 = build_model_config(**{**TINY, "aspect_ratio": 5}, mlp_type="swiglu")
        self.assertNotEqual(non_mult3.n_embd % 3, 0)
        with self.assertRaisesRegex(ValueError, "penultimate slot"):
            build_model_config(depth=4, mid_depth_read=True)
        self.assertTrue(build_model_config(depth=5, mid_depth_read=True).mid_depth_read)

    def test_budget_flags_keep_exact_steps_and_declared_budgets(self):
        steps = 2**53 + 1  # a float round trip cannot preserve this integer
        plan = {"models": {"toy": TINY}, "train": [
            {"model": "toy", "stage": "pretraining", "steps": steps, "batch_size": 3},
            {"model": "toy", "stage": "sft", "steps": steps, "batch_size": 3},
            {"model": "toy", "stage": "rl", "math_tokens": 12345, "code_tokens": 123456},
        ], "data": [{"source": "selection", "flops": 12345678}]}
        report = cost(plan)
        pt, sft, rl, data = training_flags(plan, report)
        for stage in (pt, sft):
            self.assertIn(f"--num-iterations {steps} --batch-size 3", stage[1])
        self.assertTrue(rl[1].endswith("--math-tokens 12345 --code-tokens 123456"))
        self.assertEqual(json.loads("{" + data[1] + "}"), {"data_flops": 12345678})

    def test_budget_prices_and_renders_integral_json_counts(self):
        stages = json.loads('''[
            {"model": "toy", "stage": "pretraining", "steps": 120.0, "batch_size": 3.0},
            {"model": "toy", "stage": "sft", "steps": 7.0, "batch_size": 2.0}
        ]''')
        plan = {"models": {"toy": TINY}, "train": stages}
        report = cost(plan)
        self.assertIs(type(report["total"]), int)
        self.assertEqual(report["total"], (120 * 3 + 7 * 2) * TINY["max_seq_len"]
                         * report["models"]["toy"].estimate_flops())
        pt, sft = training_flags(plan, report)
        self.assertTrue(pt[1].endswith("--num-iterations 120 --batch-size 3"))
        self.assertTrue(sft[1].endswith("--num-iterations 7 --batch-size 2"))
        self.assertIs(type(stages[0]["steps"]), float)  # Do not mutate the supplied plan.

        for index, label, field, value in ((0, "pretraining", "steps", 120.5), (1, "sft", "batch_size", 2.5)):
            invalid = [stage | ({field: value} if i == index else {}) for i, stage in enumerate(stages)]
            with (self.subTest(field=field),
                  self.assertRaisesRegex(ValueError, f"toy {label} {field} must be an integer count")):
                cost(plan | {"train": invalid})

    def test_budget_flags_round_down_and_do_not_start_empty_stage(self):
        plan = {"models": {"toy": TINY}, "train": [
            {"model": "toy", "stage": "pretraining", "fill": True, "batch_size": 3},
            {"model": "toy", "stage": "pretraining", "steps": 1, "batch_size": 3},
        ]}
        with torch.device("meta"):
            flops_per_step = GPT(build_model_config(**TINY)).estimate_flops() * 3 * TINY["max_seq_len"]
        fill, first = training_flags(plan, cost(plan, budget=2 * flops_per_step - 1))
        self.assertNotIn("--num-iterations", fill[1])
        self.assertIn("--depth 12", first[1])
        self.assertNotIn("--init-from", first[1])
        fill, continuation = training_flags(plan, cost(plan, budget=3 * flops_per_step - 1))
        self.assertIn("--num-iterations 1", fill[1])
        self.assertIn("--init-from", continuation[1])

    def test_full_cycle_cli_config_and_plan(self):
        spec = {**TINY, "full_depth_cycle": True}
        parser = argparse.ArgumentParser()
        add_model_architecture_arguments(parser)
        argv = model_architecture_argv(**spec)
        self.assertIn("--full-depth-cycle", argv)
        self.assertNotIn("--shared-depth", argv)
        self.assertEqual(build_model_config(**vars(parser.parse_args(argv))), build_model_config(**spec))
        with self.assertRaises(SystemExit):
            parser.parse_args([*argv, "--shared-depth"])
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            build_model_config(**spec, shared_depth=True)
        with self.assertRaisesRegex(ValueError, "12 logical slots"):
            build_model_config(depth=10, full_depth_cycle=True)
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            build_model_config(**TINY, full_depth_cycle=1)
        plan = {"models": {"cycle": spec}, "train": [{"model": "cycle", "steps": 2, "batch_size": 3, "seed": 17}]}
        report = cost(plan)
        self.assertEqual(report["total"], report["models"]["cycle"].estimate_flops() * 48)
        self.assertIn(" ".join(argv), training_flags(plan, report)[0][1])

    def test_provision_accepts_previous_resolved_config(self):
        cfg = build_model_config(**TINY, vocab_size=64, shared_depth=True)
        previous_config = asdict(cfg)
        for name in (*MODEL_TREATMENT_FIELDS, "full_depth_cycle", "laplacian_heads"):
            previous_config.pop(name)
        model = provision_model(previous_config, "cpu", 17)
        self.assertEqual(model.config, cfg)
        self.assertEqual(model.block_sources, SOURCES)

    def test_native_candidate_graph_shapes_and_executed_math(self):
        arms = ({"n_kv_head": 2}, {"mlp_type": "swiglu"}, {"shared_depth": True},
                {"mid_depth_read": True}, {"full_depth_cycle": True}, {"laplacian_heads": 3})
        for spec in arms:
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
                # The math kernel computes the masked upper triangle during prefill.
                # The official estimate counts only causal pairs.
                self.assertEqual(prefill.get_total_flops(),
                                 model.estimate_prefill_flops(t) + 2 * cfg.n_layer * d * t * (t - 1) - 2 * 24)
                self.assertEqual(decode.get_total_flops(), model.estimate_decode_flops(t))

    def test_shared_gradients_are_sum_of_independent_visits(self):
        cfg = build_model_config(**TINY, vocab_size=64, shared_depth=True)
        self.assert_shared_gradients_match_untied(cfg, SOURCES, range(2, 6), 4)

    def test_full_cycle_gradients_are_sum_of_independent_visits(self):
        cfg = build_model_config(**TINY, vocab_size=64, full_depth_cycle=True)
        self.assert_shared_gradients_match_untied(cfg, FULL_CYCLE_SOURCES, range(6), 6)

    def assert_shared_gradients_match_untied(self, cfg, sources, owners, stride):
        # Cast each visit's gradient to FP32 before accumulation so the sum
        # doesn't round in BF16.
        with patch("nanochat.gpt.COMPUTE_DTYPE", torch.bfloat16), sdpa_kernel(SDPBackend.MATH):
            shared = make_model(cfg, active=True)
            with torch.no_grad():
                shared.resid_lambdas.copy_(torch.linspace(0.85, 1.15, cfg.n_layer))
                shared.x0_lambdas.copy_(torch.linspace(0.15, -0.15, cfg.n_layer))
            separate = make_model(replace(cfg, shared_depth=False, full_depth_cycle=False), active=True)
            source_state = shared.state_dict()
            untied_state = source_state.copy()
            for logical, source in enumerate(sources):
                if logical != source:
                    for suffix in ATTN_PROJECTIONS + MLP_PROJECTIONS:
                        untied_state[f"transformer.h.{logical}.{suffix}"] = source_state[f"transformer.h.{source}.{suffix}"]
            separate.load_state_dict(untied_state, strict=True)
            with torch.no_grad():
                torch.testing.assert_close(shared(IDS), separate(IDS), rtol=0, atol=0)
            targets = IDS.roll(-1, dims=1)
            actual_loss, expected_loss = shared(IDS, targets), separate(IDS, targets)
            torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
            actual_loss.backward()
            expected_loss.backward()
        shared_parameters = dict(shared.named_parameters())
        separate_parameters = dict(separate.named_parameters())
        self.assertEqual(shared.block_sources, sources)
        self.assertEqual(len(shared.state_dict()), len(separate.state_dict()) - len(owners) * 6)
        for owner in owners:
            for suffix in ATTN_PROJECTIONS + MLP_PROJECTIONS:
                first = f"transformer.h.{owner}.{suffix}"
                second = f"transformer.h.{owner + stride}.{suffix}"
                self.assertNotIn(second, source_state)
                a, b = separate_parameters[first].grad, separate_parameters[second].grad
                self.assertEqual(a.dtype, torch.float32)
                self.assertGreater(a.abs().max(), 0)
                self.assertGreater(b.abs().max(), 0)
                torch.testing.assert_close(shared_parameters[first].grad, a + b, rtol=0, atol=0)
        for first in (owner for owner in owners if owner % 2):
            # Repeated odd slots must still use distinct logical gates and tables.
            second = first + stride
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
            self.assertEqual(report["status"], "partial", report)  # No tokenizer was supplied for Engine checks.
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
                    raw = {key: value for key, value in asdict(cfg).items() if key not in MODEL_TREATMENT_FIELDS}
                    state = model.state_dict()
                    raw.pop("full_depth_cycle")  # C0 and C5 artifacts produced before full looping.
                    raw.pop("laplacian_heads")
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
                            restored.transformer.h[2].attn.c_q.register_forward_hook(lambda *_, calls=calls: calls.append(2)):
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
                                lambda _m, _args, out, slot=slot, captures=captures: captures.__setitem__(slot, out.float())))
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

    def test_full_cycle_checkpoint_cache_work_and_loop_receipt(self):
        tokenizer = make_tokenizer()
        cfg = build_model_config(**TINY, vocab_size=tokenizer.get_vocab_size(), full_depth_cycle=True)
        model = make_model(cfg, active=True).eval()
        with TemporaryDirectory() as tmp, sdpa_kernel(SDPBackend.MATH):
            root = Path(tmp)
            tokenizer_dir = root / "tokenizer"
            tokenizer.save(tokenizer_dir)
            path = root / "base_checkpoints" / "cycle"
            save_checkpoint(path, 1, model.state_dict(), model.setup_optimizer().state_dict(),
                            {"step": 1, "model_config": asdict(cfg)})
            restored, _, _ = load_checkpoint_model(path, 1, torch.device("cpu"), "eval", tokenizer_dir=tokenizer_dir)
            _, optimizer_state, _ = load_checkpoint(path, 1, torch.device("cpu"), load_optimizer=True)
            optimizer = restored.setup_optimizer()
            optimizer.load_state_dict(optimizer_state)
            self.assertEqual(restored.config, cfg)
            self.assertEqual(restored.block_sources, FULL_CYCLE_SOURCES)
            owners = [(id(p), group["kind"]) for group in optimizer.param_groups for p in group["params"]]
            self.assertCountEqual([pid for pid, _ in owners], map(id, restored.parameters()))
            by_id = dict(owners)
            for i, slot in enumerate(restored.transformer.h):
                if i < 6:
                    self.assertEqual(by_id[id(slot.attn.c_q.weight)], "muon")
                else:
                    self.assertIsNone(slot.mlp)
                    self.assertFalse(hasattr(slot.attn, "c_q"))

            outputs = {}
            with ExitStack() as stack, torch.inference_mode():
                for i in (5, 6, 10, 11):
                    stack.enter_context(restored.transformer.h[i].register_forward_hook(
                        lambda _m, _args, out, i=i: outputs.__setitem__(i, out)))
                baseline = restored(IDS)
                torch.testing.assert_close(baseline, model(IDS), rtol=0, atol=0)
            midpoint, last_first_pass = outputs[6], outputs[5]
            one = restored.diagnostic_loop_logits(IDS, passes=1, return_metrics=True)
            with torch.inference_mode():
                backed_out = last_first_pass - restored.backout_lambda.to(last_first_pass.dtype) * last_first_pass
                normalized = nn.functional.rms_norm(backed_out, (cfg.n_embd,))
                expected_one = 15 * (restored.lm_head(normalized)[..., :cfg.vocab_size].float() / 15).tanh()
            torch.testing.assert_close(one["logits"], expected_one, rtol=0, atol=0)
            self.assertIsNone(one["second_pass_delta_rms"])

            examples_path = root / "frozen.json"
            examples_path.write_text(json.dumps([
                {"id": "synthetic", "tokens": [*IDS[0].tolist(), 50], "mask": [0] + [1] * IDS.numel()},
            ]))
            args = argparse.Namespace(model="base:cycle:1", examples=examples_path, device="cpu",
                                      tolerance=1e-6, run_id="synthetic")
            with patch.dict("os.environ", {"NANOCHAT_BASE_DIR": tmp, "DIAGNOSTICS_SOURCE_REVISION": "synthetic"}):
                receipt = probes._loop_command(args)
            self.assertEqual(receipt["status"], "ok")
            self.assertTrue(receipt["two_pass_stock_parity"])
            self.assertEqual(receipt["checkpoint"]["meta_sha256"], sha256_file(path / "meta_000001.json"))
            self.assertEqual(receipt["checkpoint"]["tag"], "cycle")
            self.assertTrue(any("backout source" in note for note in receipt["notes"]))
            row, = receipt["examples"]
            one_visit, two_visit = row["logical_visits"]
            self.assertEqual([(v["slot"], v["matrix_owner"]) for v in one_visit], list(enumerate(range(6))))
            self.assertEqual([(v["slot"], v["matrix_owner"]) for v in two_visit], list(enumerate(FULL_CYCLE_SOURCES)))
            self.assertEqual(row["visit_activation_rms"], [[v["output_rms"] for v in arm] for arm in (one_visit, two_visit)])
            self.assertAlmostEqual(two_visit[11]["output_rms"], outputs[11].float().square().mean().sqrt().item(), places=5)
            self.assertAlmostEqual(two_visit[6]["residual_change_rms"],
                                   (midpoint.float() - last_first_pass.float()).square().mean().sqrt().item(), places=5)
            self.assertAlmostEqual(two_visit[11]["residual_change_rms"],
                                   (outputs[11].float() - outputs[10].float()).square().mean().sqrt().item(), places=5)
            cycle_delta = (outputs[11].float() - last_first_pass.float()).square().mean().sqrt().item()
            self.assertGreater(cycle_delta, 0)
            self.assertAlmostEqual(row["second_pass_delta_rms"], cycle_delta, places=5)
            receipt_path = root / "loop.json"
            receipt_path.write_text(json.dumps(receipt, allow_nan=False))
            slot = {"receipt": receipt_path.name, "receipt_sha256": sha256_file(receipt_path),
                    "examples": examples_path.name, "examples_sha256": sha256_file(examples_path)}
            bound = decision._bound_receipt(root, slot, "loop-probe", "synthetic", "synthetic", {})
            evidence = decision._loop_evidence(root, slot, bound, {
                "stage": "base", "tag": "cycle", "step": 1,
                "meta_sha256": sha256_file(path / "meta_000001.json"),
            })
            self.assertEqual(evidence["activation"]["status"], "observed")
            self.assertEqual(evidence["valid_targets"], IDS.numel())

            with torch.inference_mode():
                cache = make_cache(cfg)
                logits_close(restored(IDS, kv_cache=cache), baseline)
                for i in range(6):
                    self.assertFalse(torch.equal(cache.k_cache[i], cache.k_cache[i + 6]))
                    self.assertFalse(torch.equal(cache.v_cache[i], cache.v_cache[i + 6]))

            report = probe_model(restored, length=4)
            self.assertEqual(report["status"], "partial", report)  # This probe omits the tokenizer and Engine checks.
            self.assertEqual(report["model"]["physical_block_modules"], 6)
            self.assertEqual(report["model"]["block_projection_sources"], list(FULL_CYCLE_SOURCES))
            self.assertEqual(report["parity"]["cache_shape"][0], 12)
            for phase in report["counts"].values():
                self.assertEqual(len(phase["sdpa_calls"]), 12)
                self.assertEqual(phase["unreconciled_flops"], 0)
                self.assertEqual([p["module"] for p in phase["projections"] if p["module"].endswith(".attn.c_q")],
                                 [f"transformer.h.{i}.attn.c_q" for i in FULL_CYCLE_SOURCES])
            self.assertTrue(all(check["ok"] for check in report["parity"]["ordinary"].values()))
            self.assertTrue(all(check["ok"] for item in report["parity"]["ragged"] for check in item["checks"].values()))
            self.assertFalse(restored.training)

    def test_matrix_optimizer_step_keeps_one_owner_and_static_adamw_decay(self):
        cfg = build_model_config(depth=12, aspect_ratio=2, head_dim=8, max_seq_len=3,
                                 vocab_size=64, full_depth_cycle=True)
        ids = IDS[:, :3]
        decay, initial_lr, multiplier = 0.2, 0.02, 0.5
        # Execute the supplied kernels eagerly to avoid whole-kernel compilation for this tiny fixture.
        with sdpa_kernel(SDPBackend.MATH), \
                patch.object(optim, "adamw_step_fused", optim.adamw_step_fused.__wrapped__), \
                patch.object(optim, "muon_step_fused", optim.muon_step_fused.__wrapped__):
            others = None
            for kind in ("muon", "adamw"):
                with self.subTest(kind=kind):
                    model = make_model(cfg, active=True)
                    trunk_ids = {id(p) for p in model.transformer.h.parameters()}
                    weight = model.transformer.h[0].attn.c_q.weight
                    before = weight.detach().clone()
                    model(ids, ids.roll(-1, dims=1)).backward()
                    grad = weight.grad
                    self.assertTrue(grad.isfinite().all())
                    self.assertGreater(grad.abs().max(), 0)
                    option = {} if kind == "muon" else {"matrix_optimizer": kind}
                    optimizer = model.setup_optimizer(matrix_lr=initial_lr, weight_decay=decay, **option)
                    groups = optimizer.param_groups
                    self.assertCountEqual([id(p) for g in groups for p in g["params"]], map(id, model.parameters()))
                    matrix_groups = [g for g in groups if any(id(p) in trunk_ids for p in g["params"])]
                    self.assertCountEqual([id(p) for g in matrix_groups for p in g["params"]], trunk_ids)
                    nontrunk = [{k: v for k, v in g.items() if k != "params"} for g in groups
                                if all(id(p) not in trunk_ids for p in g["params"])]
                    if others is None:
                        others = nontrunk
                    else:
                        self.assertEqual(nontrunk, others)
                    for group in matrix_groups:
                        self.assertEqual(group["kind"], kind)
                        self.assertEqual(group["initial_lr"], initial_lr)
                        self.assertEqual(group["weight_decay"], decay)
                    if kind == "adamw":
                        group, = matrix_groups
                        self.assertEqual(group["betas"], (0.9, 0.95))
                        self.assertEqual(group["eps"], 1e-10)
                    for group in groups:
                        group["lr"] = group["initial_lr"] * multiplier
                    optimizer.step()
                    self.assertTrue(weight.isfinite().all())
                    self.assertGreater((weight - before).abs().max(), 0)
                    if kind == "adamw":
                        lr = initial_lr * multiplier
                        expected = before * (1 - lr * decay) - lr * grad / (grad.abs() + 1e-10)
                        torch.testing.assert_close(weight, expected, atol=2e-7, rtol=2e-6)
                        self.assertCountEqual(map(id, optimizer.state), map(id, model.parameters()))
                        self.assertEqual(optimizer.state[weight]["step"], 1)
                        self.assertEqual(optimizer.state[weight]["exp_avg"].shape, weight.shape)
                    else:
                        for group in matrix_groups:
                            first, *other = group["params"]
                            self.assertIn("momentum_buffer", optimizer.state[first])
                            for p in other:
                                self.assertNotIn(p, optimizer.state)

    def test_short_window_at_real_1024_context_edge(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        tokenizer = make_tokenizer()
        cfg = build_model_config(depth=4, aspect_ratio=12, head_dim=8, max_seq_len=1024,
                                 window_pattern="SSSL", vocab_size=tokenizer.get_vocab_size())
        model = make_model(cfg, active=True).eval()
        self.assertEqual(model.window_sizes, [(256, 0)] * 3 + [(1024, 0)])
        width = cfg.n_embd
        weights = model.num_matmul_params()
        self.assertEqual(model.estimate_flops(), 6 * weights + 12 * width * (3 * 257 + 1024))
        kv_bytes = model.kv_bytes_per_token() // cfg.n_layer
        for tokens in (256, 257, 258, 259, 1025):
            with self.subTest(tokens=tokens):
                retained_keys = 3 * min(tokens, 257) + min(tokens, 1024)
                self.assertEqual(model.estimate_decode_flops(tokens), 2 * weights + 4 * width * retained_keys)
                self.assertEqual(model.kv_read_bytes(tokens), kv_bytes * retained_keys)
                expected_pairs = sum(3 * min(t, 257) + min(t, 1024) for t in range(1, tokens + 1))
                self.assertEqual(model.estimate_prefill_flops(tokens),
                                 2 * weights * tokens + 4 * width * expected_pairs)
        ids = torch.randint(cfg.vocab_size, (1, 259), generator=torch.Generator().manual_seed(101))
        other = ids.flip(dims=(1,))
        sdpa = nn.functional.scaled_dot_product_attention
        calls = []

        def capture(q, k, v, **kwargs):
            calls.append((k, kwargs.get("attn_mask"), kwargs.get("is_causal", False)))
            return sdpa(q, k, v, **kwargs)

        with sdpa_kernel(SDPBackend.MATH), torch.inference_mode():
            with patch.object(nn.functional, "scaled_dot_product_attention", side_effect=capture):
                full = model(ids)
            self.assertGreater((full[:, 256] - full[:, 257]).abs().max().item(), 1e-5)
            self.assertEqual(len(calls), 4)
            for _, mask, _ in calls[:3]:
                for query in (256, 257, 258):
                    actual = mask[query].nonzero().flatten().tolist()
                    self.assertEqual(actual, list(range(query - 256, query + 1)))
            self.assertTrue(calls[-1][2])

            cache = make_cache(cfg)
            logits_close(model(ids[:, :256], kv_cache=cache), full[:, :256])
            for pos in (256, 257, 258):
                calls.clear()
                with patch.object(nn.functional, "scaled_dot_product_attention", side_effect=capture):
                    step = model(ids[:, pos:pos+1], kv_cache=cache)
                logits_close(step, full[:, pos:pos+1])
                self.assertEqual(cache.get_pos(), pos + 1)
                for slot, (k, mask, _) in enumerate(calls):
                    start = pos - 256 if slot < 3 else 0
                    expected = cache.k_cache[slot, :, start:pos+1].transpose(1, 2)
                    torch.testing.assert_close(k, expected, rtol=0, atol=0)
                    self.assertIsNone(mask)

            ragged = make_cache(cfg, rows=2, ragged=True)
            sequences, starts = (ids, other), (255, 257)
            refs = (full, model(other))
            for row, (seq, start) in enumerate(zip(sequences, starts)):
                prefix = make_cache(cfg)
                model(seq[:, :start], kv_cache=prefix)
                ragged.prefill_rows(prefix, row, row + 1)
            for offset in (0, 1):
                poses = [start + offset for start in starts]
                step_ids = torch.cat([seq[:, pos:pos+1] for seq, pos in zip(sequences, poses)])
                calls.clear()
                with patch.object(nn.functional, "scaled_dot_product_attention", side_effect=capture):
                    step = model(step_ids, kv_cache=ragged)
                self.assertEqual(ragged.cache_seqlens.tolist(), [pos + 1 for pos in poses])
                for row, (pos, ref) in enumerate(zip(poses, refs)):
                    logits_close(step[row:row+1], ref[:, pos:pos+1])
                    for slot, (_, mask, _) in enumerate(calls):
                        actual = mask[row, 0, 0].nonzero().flatten().tolist()
                        start = max(0, pos - 256) if slot < 3 else 0
                        self.assertEqual(actual, list(range(start, pos + 1)))

        # Exercise the public D01 observer at its actual C10 acceptance length.
        with torch.no_grad():
            model.lm_head.weight[256:].zero_()
        report = probe_model(model, length=259, tokenizer=tokenizer)
        self.assertEqual(report["status"], "ok", report)
        self.assertEqual(report["runtime"]["backend"], "math SDPA")
        self.assertEqual(report["limits"], [])
        self.assertEqual(report["model"]["unobserved_short_window_edges"], [])
        self.assertTrue(all(c["ok"] for c in report["parity"]["ordinary"].values()))
        self.assertTrue(all(c["ok"] for row in report["parity"]["ragged"] for c in row["checks"].values()))
        self.assertTrue(all(c["ok"] for c in report["parity"]["engine"].values()))
        # Prefill drops 1 + 2 oldest keys at queries 257 and 258. The first
        # measured ragged queries are at positions 1 and 257: row 0 keeps
        # keys 0–1, and row 1 keeps 1–257 (short) or 0–257 (full).
        observations = report["counts"]
        dense_prefill_pairs = 259 * 260 // 2
        for phase, short_pairs, long_pairs in (
            ("prefill", dense_prefill_pairs - 3, dense_prefill_pairs),
            ("ragged_decode", 2 + 257, 2 + 258),
        ):
            attention = observations[phase]["sdpa_calls"]
            self.assertEqual([a["logical_query_key_pairs"] for a in attention], [short_pairs] * 3 + [long_pairs])
            self.assertTrue(all(a["matches_independent_causal_window"] for a in attention))
        with self.assertRaisesRegex(ValueError, "259"):
            probe_model(model, length=260, tokenizer=tokenizer)

    def test_laplacian_half_heads_against_stock_attention_and_gradients(self):
        spec = {**TINY, "laplacian_heads": 3}
        cfg = build_model_config(**spec, vocab_size=64)
        parser = argparse.ArgumentParser()
        add_model_architecture_arguments(parser)
        argv = model_architecture_argv(**spec)
        self.assertIn("--laplacian-heads", argv)
        self.assertEqual(build_model_config(**vars(parser.parse_args(argv)), vocab_size=64), cfg)
        for heads in (-1, 7, True):
            with self.subTest(heads=heads), self.assertRaisesRegex(ValueError, "query head count"):
                build_model_config(**TINY, laplacian_heads=heads)
        with self.assertRaisesRegex(ValueError, "matching query and KV"):
            build_model_config(**spec, n_kv_head=2)

        with patch("nanochat.gpt.COMPUTE_DTYPE", torch.float32), sdpa_kernel(SDPBackend.MATH):
            stock = make_model(replace(cfg, laplacian_heads=0), active=True).eval()
            model = make_model(cfg, active=True).eval()
            model.load_state_dict(stock.state_dict(), strict=True)
            attn, ref_attn = model.transformer.h[1].attn, stock.transformer.h[1].attn
            attn_args = ((model.cos[:, :IDS.size(1)], model.sin[:, :IDS.size(1)]), model.window_sizes[1], None)
            x = model.transformer.wte(IDS).detach().requires_grad_()
            ve = model.value_embeds["1"](IDS).detach().requires_grad_()
            ref_x, ref_ve = x.detach().requires_grad_(), ve.detach().requires_grad_()
            actual_pre_proj, stock_pre_proj, projected_v, gate_logits = [], [], [], []
            with ExitStack() as stack:
                stack.enter_context(attn.c_proj.register_forward_pre_hook(lambda _m, args: actual_pre_proj.append(args[0])))
                stack.enter_context(ref_attn.c_proj.register_forward_pre_hook(lambda _m, args: stock_pre_proj.append(args[0])))
                stack.enter_context(ref_attn.c_v.register_forward_hook(lambda _m, _a, out: projected_v.append(out)))
                stack.enter_context(ref_attn.ve_gate.register_forward_hook(lambda _m, _a, out: gate_logits.append(out)))
                actual_projection = attn(x, ve, *attn_args)
                ref_attn(ref_x, ref_ve, *attn_args)
            shape = (1, IDS.size(1), 6, 8)
            local_value = projected_v[0].reshape(shape) + 3 * gate_logits[0].sigmoid().unsqueeze(-1) * ref_ve.reshape(shape)
            stock_context = stock_pre_proj[0].reshape(shape)
            mixed = actual_pre_proj[0].reshape(shape)
            torch.testing.assert_close(mixed[:, :, :3], (local_value - stock_context)[:, :, :3])
            torch.testing.assert_close(mixed[:, :, 3:], stock_context[:, :, 3:], rtol=0, atol=0)
            torch.testing.assert_close(mixed[:, :1, :3], torch.zeros_like(mixed[:, :1, :3]))
            self.assertGreater(mixed[:, -1, :3].abs().max(), 0)
            # A last-position Laplacian head uses both the current value and earlier values.
            value_grad, = torch.autograd.grad(mixed[:, -1, :3].square().sum(), [ve], retain_graph=True)
            self.assertGreater(value_grad[0, 0, :24].abs().max(), 0)
            self.assertGreater(value_grad[0, -1, :24].abs().max(), 0)
            self.assertEqual(int(value_grad[..., 24:].count_nonzero()), 0)
            heads = torch.arange(6).view(1, 1, 6, 1) < 3
            expected_mix = torch.where(heads, local_value - stock_context, stock_context)
            reference_projection = nn.functional.linear(expected_mix.flatten(2), ref_attn.c_proj.weight)
            torch.testing.assert_close(actual_projection, reference_projection)
            actual = torch.autograd.grad(actual_projection.square().sum(), (x, ve, *attn.parameters()))
            expected = torch.autograd.grad(reference_projection.square().sum(), (ref_x, ref_ve, *ref_attn.parameters()))
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)

    def test_laplacian_strict_checkpoint_and_fixed_runtime_parity(self):
        tokenizer = make_tokenizer()
        cfg = build_model_config(**TINY, vocab_size=tokenizer.get_vocab_size(), laplacian_heads=3)
        model = make_model(cfg, active=True).eval()
        with TemporaryDirectory() as tmp, sdpa_kernel(SDPBackend.MATH), torch.no_grad():
            tokenizer_dir = Path(tmp) / "tokenizer"
            tokenizer.save(tokenizer_dir)
            save_checkpoint(tmp, 1, model.state_dict(), None, {"step": 1, "model_config": asdict(cfg)})
            restored, _, _ = load_checkpoint_model(tmp, 1, torch.device("cpu"), "eval", tokenizer_dir=tokenizer_dir)
            self.assertEqual(restored.config, cfg)
            torch.testing.assert_close(restored(IDS), model(IDS), rtol=0, atol=0)
            with torch.device("meta"):
                stock = GPT(replace(cfg, laplacian_heads=0))
            self.assertEqual(set(stock.state_dict()), set(restored.state_dict()))
            self.assertEqual(restored.kv_bytes_per_token(), stock.kv_bytes_per_token())
            self.assertGreater((restored(IDS[:, :2])[:, 1] - restored(IDS[:, :2])[:, 0]).abs().max(), 0)
            # Keep free greedy sampling on ordinary tokens. The scripted path still
            # drives the real engine through tools and both termination markers.
            restored.lm_head.weight[256:].zero_()
            report = probe_model(restored, length=4, tokenizer=tokenizer)
            self.assertEqual(report["status"], "ok", report)
            self.assertTrue(all(c["ok"] for c in report["parity"]["ordinary"].values()))
            self.assertTrue(all(c["ok"] for row in report["parity"]["ragged"] for c in row["checks"].values()))
            self.assertTrue(all(c["ok"] for c in report["parity"]["engine"].values()))

    def test_upgrade2_swiglu_64_aligned_width_and_c1_flops(self):
        with torch.device("meta"):
            m768 = GPT(build_model_config(depth=12, aspect_ratio=64, head_dim=128, mlp_type="swiglu"))
            m640 = GPT(build_model_config(depth=16, aspect_ratio=40, head_dim=128, mlp_type="swiglu"))
        self.assertEqual(m768.transformer.h[0].mlp.c_fc.weight.shape, (2048, 768))
        self.assertEqual(m768.transformer.h[0].mlp.c_gate.weight.shape, (2048, 768))
        self.assertEqual(m768.transformer.h[0].mlp.c_proj.weight.shape, (768, 2048))
        self.assertEqual(m640.transformer.h[0].mlp.c_fc.weight.shape, (1728, 640))
        self.assertEqual(m640.transformer.h[0].mlp.c_gate.weight.shape, (1728, 640))
        self.assertEqual(m640.transformer.h[0].mlp.c_proj.weight.shape, (640, 1728))
        # Exact FLOP verification on a non-multiple-of-3 width (n_embd = 40 -> 64-aligned width = 128)
        cfg = build_model_config(depth=4, aspect_ratio=10, head_dim=8, max_seq_len=8, vocab_size=64, mlp_type="swiglu")
        self.assertEqual(cfg.n_embd, 40)
        model = make_model(cfg, active=True)
        self.assertEqual(model.transformer.h[0].mlp.c_fc.weight.shape, (128, 40))
        with sdpa_kernel(SDPBackend.MATH):
            with FlopCounterMode(display=False) as fc:
                loss = model(IDS, IDS.roll(-1, dims=1))
                loss.backward()
            self.assertEqual(fc.get_total_flops(), model.estimate_flops() * IDS.size(1) - 6 * 24)

    def test_upgrade1_attn_gate_headwise_and_gated_laplacian(self):
        tokenizer = make_tokenizer()
        with self.assertRaisesRegex(ValueError, "Unknown attn_gate"):
            build_model_config(**TINY, attn_gate="bad")
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            build_model_config(**TINY, attn_gate="gated_laplacian", laplacian_heads=2)

        for mode, kv_heads in (("headwise", 6), ("gated_laplacian", 6), ("gated_laplacian", 2)):
            with self.subTest(mode=mode, kv_heads=kv_heads), sdpa_kernel(SDPBackend.MATH):
                spec = {**TINY, "attn_gate": mode, "n_kv_head": kv_heads, "mlp_type": "swiglu"}
                parser = argparse.ArgumentParser()
                add_model_architecture_arguments(parser)
                argv = model_architecture_argv(**spec)
                self.assertEqual(build_model_config(**vars(parser.parse_args(argv))), build_model_config(**spec))
                cfg = build_model_config(**spec, vocab_size=tokenizer.get_vocab_size())
                model = make_model(cfg, active=True)
                # Verify zero-init of c_attn_gate and exact gate shape
                expected_rows = cfg.n_head if mode == "headwise" else 2 * cfg.n_head
                gate = model.transformer.h[0].attn.c_attn_gate
                self.assertEqual(gate.weight.shape, (expected_rows, cfg.n_embd))
                self.assertTrue(torch.equal(gate.weight, torch.zeros_like(gate.weight)))
                # Perturb gate weights to exercise non-trivial sigmoid/tanh path
                with torch.no_grad():
                    for b in model.transformer.h:
                        b.attn.c_attn_gate.weight.normal_(std=0.2)
                # Exact train/prefill/decode FLOPs
                with FlopCounterMode(display=False) as counter:
                    loss = model(IDS, IDS.roll(-1, dims=1))
                    loss.backward()
                self.assertEqual(counter.get_total_flops(), model.estimate_flops() * IDS.size(1) - 6 * 24)
                for p in model.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(p.grad.isfinite().all())
                self.assertGreater(gate.weight.grad.abs().max().item(), 0.0)
                # Optimizer ordering & RL group check
                opt = model.setup_optimizer()
                self.assertEqual(opt.param_groups[-1]["kind"], "muon")
                gate_owners = [g["kind"] for g in opt.param_groups for p in g["params"] if p is gate.weight]
                self.assertEqual(gate_owners, ["muon"])
                rl_opt = rl.setup_optimizer(model)
                rl_gate_owners = [g["kind"] for g in rl_opt.param_groups for p in g["params"] if p is gate.weight]
                self.assertEqual(rl_gate_owners, ["muon"])
                # Strict checkpoint reload & D01 probe
                with TemporaryDirectory() as tmp:
                    tok_dir = Path(tmp) / "tokenizer"
                    tokenizer.save(tok_dir)
                    save_checkpoint(tmp, 1, model.state_dict(), opt.state_dict(), {"step": 1, "model_config": asdict(cfg)})
                    restored, _, _ = load_checkpoint_model(tmp, 1, torch.device("cpu"), "eval", tokenizer_dir=tok_dir)
                    self.assertEqual(restored.config, cfg)
                    with torch.no_grad():
                        torch.testing.assert_close(restored(IDS), model.eval()(IDS), rtol=0, atol=0)
                        restored.lm_head.weight[256:].zero_()
                    report = probe_model(restored, length=4, tokenizer=tokenizer)
                    self.assertEqual(report["status"], "ok", report)
                    for phase in report["counts"].values():
                        self.assertEqual(phase["unreconciled_flops"], 0)
        # Verify shared_depth + attn_gate accounts for repeated c_attn_gate uses
        shared_gate_cfg = build_model_config(**TINY, vocab_size=64, shared_depth=True, attn_gate="headwise")
        shared_gate_model = make_model(shared_gate_cfg, active=True)
        with sdpa_kernel(SDPBackend.MATH):
            with FlopCounterMode(display=False) as fc:
                loss = shared_gate_model(IDS, IDS.roll(-1, dims=1))
                loss.backward()
            self.assertEqual(fc.get_total_flops(), shared_gate_model.estimate_flops() * IDS.size(1) - 6 * 24)

    def test_upgrade3_gated_residual_and_attn_res_blocks(self):
        tokenizer = make_tokenizer()
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            build_model_config(**TINY, gated_residual=True, attn_res_blocks=4)
        with self.assertRaisesRegex(ValueError, "attn_res_blocks"):
            build_model_config(depth=4, attn_res_blocks=9)
        with self.assertRaisesRegex(ValueError, "shared_depth"):
            build_model_config(**TINY, gated_residual=True, shared_depth=True)
        with self.assertRaisesRegex(ValueError, "mid_depth_read"):
            build_model_config(**TINY, attn_res_blocks=4, mid_depth_read=True)
        with self.assertRaisesRegex(ValueError, "unet_skips"):
            build_model_config(**TINY, gated_residual=True, unet_skips=True)

        for label, extra in (("gated_residual", {"gated_residual": True}), ("attn_res_blocks", {"attn_res_blocks": 5})):
            with self.subTest(label=label), sdpa_kernel(SDPBackend.MATH):
                spec = dict(depth=4, aspect_ratio=12, head_dim=8, max_seq_len=8, mlp_type="swiglu", **extra)
                parser = argparse.ArgumentParser()
                add_model_architecture_arguments(parser)
                argv = model_architecture_argv(**spec)
                self.assertEqual(build_model_config(**vars(parser.parse_args(argv))), build_model_config(**spec))
                cfg = build_model_config(**spec, vocab_size=tokenizer.get_vocab_size())
                model = make_model(cfg, active=True)
                with torch.no_grad():
                    if cfg.gated_residual:
                        for b in model.transformer.h:
                            b.attn_read_proj.weight.normal_(std=0.2)
                            b.mlp_read_proj.weight.normal_(std=0.2)
                        model.gated_residual_readout.weight.normal_(std=0.2)
                    else:
                        for b in model.transformer.h:
                            if b.attn_res_q is not None:
                                b.attn_res_q.weight.normal_(std=0.2)
                            b.mlp_res_q.weight.normal_(std=0.2)
                            if b.attn_res_final_q is not None:
                                b.attn_res_final_q.weight.normal_(std=0.2)
                with FlopCounterMode(display=False) as fc:
                    loss = model(IDS, IDS.roll(-1, dims=1))
                    loss.backward()
                self.assertEqual(fc.get_total_flops(), model.estimate_flops() * IDS.size(1) - 6 * 24)
                for p in model.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(p.grad.isfinite().all())
                opt = model.setup_optimizer()
                self.assertEqual(opt.param_groups[-1]["kind"], "muon")
                rl_opt = rl.setup_optimizer(model)
                if cfg.attn_res_blocks > 0:
                    # All AttnRes Linear(d, 1) weights must be AdamW (lr=0.01, wd=0.01) in setup_optimizer
                    # and MUST land in "muon" (not "scalars" 40x trap) in fixed rl.py!
                    res_params = [
                        p for b in model.transformer.h
                        for m in (b.attn_res_q, b.mlp_res_q, b.attn_res_final_q)
                        if m is not None for p in m.parameters()
                    ]
                    self.assertEqual(len(res_params), 2 * cfg.n_layer)  # (2L - 1) sublayers + 1 final
                    for rp in res_params:
                        g_opt, = [g for g in opt.param_groups if any(p is rp for p in g["params"])]
                        self.assertEqual(g_opt["kind"], "adamw")
                        self.assertEqual(g_opt["lr"], 0.01)
                        self.assertEqual(g_opt["weight_decay"], 0.01)
                        g_rl, = [g for g in rl_opt.param_groups if any(p is rp for p in g["params"])]
                        self.assertEqual(g_rl["kind"], "muon")
                else:
                    g_rl, = [g for g in rl_opt.param_groups if any(p is model.gated_residual_readout.weight for p in g["params"])]
                    self.assertEqual(g_rl["kind"], "muon")
                # Strict checkpoint reload & D01 probe
                with TemporaryDirectory() as tmp:
                    tok_dir = Path(tmp) / "tokenizer"
                    tokenizer.save(tok_dir)
                    save_checkpoint(tmp, 1, model.state_dict(), opt.state_dict(), {"step": 1, "model_config": asdict(cfg)})
                    restored, _, _ = load_checkpoint_model(tmp, 1, torch.device("cpu"), "eval", tokenizer_dir=tok_dir)
                    self.assertEqual(restored.config, cfg)
                    with torch.no_grad():
                        torch.testing.assert_close(restored(IDS), model.eval()(IDS), rtol=0, atol=0)
                        restored.lm_head.weight[256:].zero_()
                    report = probe_model(restored, length=4, tokenizer=tokenizer)
                    self.assertEqual(report["status"], "ok", report)
                    for phase in report["counts"].values():
                        self.assertEqual(phase["unreconciled_flops"], 0)
                    self.assertEqual(report["training"]["absent_gradient_parameters"], 0)

    def test_upgrade4_v0_residual_and_unet_skips(self):
        tokenizer = make_tokenizer()
        with self.assertRaisesRegex(ValueError, "at least 3 layers"):
            build_model_config(depth=2, aspect_ratio=16, head_dim=8, v0_residual=True)
        with self.assertRaisesRegex(ValueError, "at least 2 layers"):
            build_model_config(depth=1, aspect_ratio=16, head_dim=8, unet_skips=True)

        for depth in (4, 5):
            with self.subTest(depth=depth), sdpa_kernel(SDPBackend.MATH):
                spec = {"depth": depth, "aspect_ratio": 12, "head_dim": 8, "max_seq_len": 8,
                            "mlp_type": "swiglu", "v0_residual": True, "unet_skips": True}
                parser = argparse.ArgumentParser()
                add_model_architecture_arguments(parser)
                argv = model_architecture_argv(**spec)
                self.assertEqual(build_model_config(**vars(parser.parse_args(argv))), build_model_config(**spec))
                cfg = build_model_config(**spec, vocab_size=tokenizer.get_vocab_size())
                stock_cfg = replace(cfg, v0_residual=False, unet_skips=False)
                model = make_model(cfg, active=True)
                stock = make_model(stock_cfg, active=True)
                # Zero FLOP overhead, zero extra matmul params
                self.assertEqual(model.estimate_flops(), stock.estimate_flops())
                self.assertEqual(model.num_matmul_params(), stock.num_matmul_params())
                self.assertEqual(model.num_stored_matmul_params(), stock.num_stored_matmul_params())
                # Exact zero-init identity vs stock
                with torch.no_grad():
                    torch.testing.assert_close(model.eval()(IDS), stock.eval()(IDS), rtol=0, atol=0)
                    model.v0_lambdas.fill_(0.25)
                    model.skip_lambdas.fill_(0.25)
                    self.assertGreater((model(IDS) - stock(IDS)).abs().max().item(), 1e-4)
                model.train()
                loss = model(IDS, IDS.roll(-1, dims=1))
                loss.backward()
                # Verify v0_lambdas receives grad ONLY on i > 0 where not has_ve(i, depth)
                for i in range(depth):
                    grad_val = model.v0_lambdas.grad[i].abs().item()
                    if i > 0 and not has_ve(i, depth):
                        self.assertGreater(grad_val, 0.0)
                    else:
                        self.assertEqual(grad_val, 0.0)
                self.assertTrue((model.skip_lambdas.grad.abs() > 0).all())
                # Optimizer group check: AdamW lr=scalar_lr*0.01, wd=0.01 BEFORE Muon loop
                opt = model.setup_optimizer(scalar_lr=0.5)
                self.assertEqual(opt.param_groups[-1]["kind"], "muon")
                for p in (model.v0_lambdas, model.skip_lambdas):
                    g, = [grp for grp in opt.param_groups if any(q is p for q in grp["params"])]
                    self.assertEqual(g["kind"], "adamw")
                    self.assertAlmostEqual(g["lr"], 0.005)
                    self.assertEqual(g["weight_decay"], 0.01)
                with TemporaryDirectory() as tmp:
                    tok_dir = Path(tmp) / "tokenizer"
                    tokenizer.save(tok_dir)
                    save_checkpoint(tmp, 1, model.state_dict(), opt.state_dict(), {"step": 1, "model_config": asdict(cfg)})
                    restored, _, _ = load_checkpoint_model(tmp, 1, torch.device("cpu"), "eval", tokenizer_dir=tok_dir)
                    with torch.no_grad():
                        restored.lm_head.weight[256:].zero_()
                    report = probe_model(restored, length=4, tokenizer=tokenizer)
                    self.assertEqual(report["status"], "ok", report)
                    for phase in report["counts"].values():
                        self.assertEqual(phase["unreconciled_flops"], 0)

    def test_upgrade5_sorted_moe_dispatch_empty_expert_grads_bias_update_and_flops(self):
        tokenizer = make_tokenizer()
        with self.assertRaisesRegex(ValueError, "swiglu"):
            build_model_config(depth=4, aspect_ratio=12, head_dim=8, mlp_type="relu2", moe_experts=4)
        with self.assertRaisesRegex(ValueError, "moe_top_k"):
            build_model_config(depth=4, aspect_ratio=12, head_dim=8, mlp_type="swiglu", moe_experts=4, moe_top_k=5)
        with self.assertRaisesRegex(ValueError, "shared_depth"):
            build_model_config(**TINY, mlp_type="swiglu", shared_depth=True, moe_experts=4)

        spec = {"depth": 4, "aspect_ratio": 12, "head_dim": 8, "max_seq_len": 8, "mlp_type": "swiglu",
                    "moe_experts": 4, "moe_top_k": 2, "moe_shared_width": 32, "moe_expert_width": 16, "moe_dense_layer0": True}
        parser = argparse.ArgumentParser()
        add_model_architecture_arguments(parser)
        argv = model_architecture_argv(**spec)
        self.assertEqual(build_model_config(**vars(parser.parse_args(argv))), build_model_config(**spec))
        argv_no_dense0 = model_architecture_argv(**(spec | {"moe_dense_layer0": False}))
        self.assertIn("--no-moe-dense-layer0", argv_no_dense0)
        self.assertFalse(build_model_config(**vars(parser.parse_args(argv_no_dense0))).moe_dense_layer0)

        cfg = build_model_config(**spec, vocab_size=tokenizer.get_vocab_size())
        model = make_model(cfg, active=True)
        self.assertNotIsInstance(model.transformer.h[0].mlp, SortedMoESwiGLU)
        for i in range(1, cfg.n_layer):
            self.assertIsInstance(model.transformer.h[i].mlp, SortedMoESwiGLU)
        # Activate MoE projections so outputs and gradients are non-trivial
        with torch.no_grad():
            for i in range(1, cfg.n_layer):
                mlp = model.transformer.h[i].mlp
                mlp.shared.c_proj.weight.normal_(std=0.25 / cfg.n_embd**0.5)
                for expert in mlp.experts:
                    expert.c_proj.weight.normal_(std=0.25 / cfg.n_embd**0.5)
        # Verify stored > active matmul params by exact (E - K) * 3 * d * w_e * n_moe_layers
        expected_inactive = (cfg.n_layer - 1) * (cfg.moe_experts - cfg.moe_top_k) * 3 * cfg.n_embd * cfg.moe_expert_width
        self.assertEqual(model.num_stored_matmul_params() - model.num_matmul_params(), expected_inactive)
        self.assertEqual(model.num_matmul_params(), model._active_matmul_params())

        # Verify SortedMoESwiGLU matches naive reference token-by-token (including bias selection vs unbiased weight norm)
        moe = model.transformer.h[1].mlp
        with torch.no_grad():
            moe.expert_bias.copy_(torch.tensor([10.0, 10.0, -10.0, -10.0]))
            x_test = torch.randn(2, 5, cfg.n_embd)
            actual = moe(x_test)
            scores = torch.softmax(moe.router(x_test), dim=-1, dtype=torch.float32)
            topk_idx = torch.topk(scores + moe.expert_bias, moe.top_k, dim=-1).indices
            topk_w = scores.gather(-1, topk_idx)
            topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(x_test.dtype)
            ref = moe.shared(x_test).clone()
            for b in range(2):
                for t in range(5):
                    for k in range(moe.top_k):
                        e = topk_idx[b, t, k].item()
                        ref[b, t] += topk_w[b, t, k] * moe.experts[e](x_test[b:b+1, t:t+1])[0, 0]
            torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-5)

        # Force empty experts (experts 2 & 3 get 0 tokens!) and verify:
        # 1) forward never mutates expert_bias
        # 2) every parameter (including empty experts) gets non-None finite grad
        # 3) MuonAdamW.step() succeeds without crashing on None grad
        # 4) update_moe_bias shifts expert_bias according to sign(avg - counts) and resets _load_accum
        with torch.no_grad():
            for i in range(1, cfg.n_layer):
                model.transformer.h[i].mlp.expert_bias.copy_(torch.tensor([5.0, 5.0, -5.0, -5.0]))
                model.transformer.h[i].mlp._load_accum.zero_()
        bias_before = [model.transformer.h[i].mlp.expert_bias.clone() for i in range(1, cfg.n_layer)]
        with sdpa_kernel(SDPBackend.MATH):
            model.train()
            with FlopCounterMode(display=False) as fc:
                loss = model(IDS, IDS.roll(-1, dims=1))
                loss.backward()
            self.assertEqual(fc.get_total_flops(), model.estimate_flops() * IDS.size(1) - 6 * 24)
            for i, before in zip(range(1, cfg.n_layer), bias_before):
                torch.testing.assert_close(model.transformer.h[i].mlp.expert_bias, before, rtol=0, atol=0)
                self.assertEqual(model.transformer.h[i].mlp._load_accum.tolist(), [8.0, 8.0, 0.0, 0.0])
            for p in model.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(p.grad.isfinite().all())
            opt = model.setup_optimizer()
            self.assertEqual(opt.param_groups[-1]["kind"], "muon")
            for i in range(1, cfg.n_layer):
                rw = model.transformer.h[i].mlp.router.weight
                g, = [grp for grp in opt.param_groups if any(p is rw for p in grp["params"])]
                self.assertEqual(g["kind"], "adamw")
            rl_opt = rl.setup_optimizer(model)
            self.assertEqual(rl_opt.param_groups[-1]["kind"], "muon")
            with patch.object(optim, "adamw_step_fused", optim.adamw_step_fused.__wrapped__), \
                    patch.object(optim, "muon_step_fused", optim.muon_step_fused.__wrapped__):
                opt.step()
            model.update_moe_bias(gamma=1e-3)
            for i, before in zip(range(1, cfg.n_layer), bias_before):
                expected = before + torch.tensor([-1e-3, -1e-3, 1e-3, 1e-3])
                torch.testing.assert_close(model.transformer.h[i].mlp.expert_bias, expected, rtol=0, atol=1e-7)
                self.assertEqual(model.transformer.h[i].mlp._load_accum.tolist(), [0.0, 0.0, 0.0, 0.0])
            # Calling again with zero accumulated load is a no-op
            model.update_moe_bias(gamma=1e-3)
            for i, before in zip(range(1, cfg.n_layer), bias_before):
                expected = before + torch.tensor([-1e-3, -1e-3, 1e-3, 1e-3])
                torch.testing.assert_close(model.transformer.h[i].mlp.expert_bias, expected, rtol=0, atol=1e-7)

            # Strict checkpoint reload (persisting non-zero expert_bias) & D01 probe
            with TemporaryDirectory() as tmp:
                tok_dir = Path(tmp) / "tokenizer"
                tokenizer.save(tok_dir)
                save_checkpoint(tmp, 1, model.state_dict(), opt.state_dict(), {"step": 1, "model_config": asdict(cfg)})
                restored, _, _ = load_checkpoint_model(tmp, 1, torch.device("cpu"), "eval", tokenizer_dir=tok_dir)
                self.assertEqual(restored.config, cfg)
                torch.testing.assert_close(
                    restored.transformer.h[1].mlp.expert_bias,
                    model.transformer.h[1].mlp.expert_bias, rtol=0, atol=0,
                )
                with torch.no_grad():
                    torch.testing.assert_close(restored(IDS), model.eval()(IDS), rtol=0, atol=0)
                    restored.lm_head.weight[256:].zero_()
                report = probe_model(restored, length=4, tokenizer=tokenizer)
                self.assertEqual(report["status"], "ok", report)
                for phase in report["counts"].values():
                    self.assertEqual(phase["unreconciled_flops"], 0)
                self.assertEqual(report["training"]["absent_gradient_parameters"], 0)

            # Verify torch.compile (aot_eager) compatibility with @torch.compiler.disable dispatch
            compiled = torch.compile(model.train(), backend="aot_eager")
            model.zero_grad(set_to_none=True)
            loss_c = compiled(IDS, IDS.roll(-1, dims=1))
            loss_c.backward()
            self.assertTrue(torch.isfinite(loss_c))
            for p in model.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(p.grad.isfinite().all())

            # Verify Dynamo cache_size_limit bump when transformer.h has >8 distinct 2D matrix shapes
            saved_limit = torch._dynamo.config.cache_size_limit
            try:
                torch._dynamo.config.cache_size_limit = 8
                wide_cfg = build_model_config(
                    depth=4, aspect_ratio=32, head_dim=64, max_seq_len=8, vocab_size=64,
                    mlp_type="swiglu", moe_experts=8, moe_top_k=2,
                    moe_shared_width=192, moe_expert_width=64, moe_dense_layer0=True,
                )
                with torch.device("meta"):
                    wide_m = GPT(wide_cfg)
                h_2d = {p.shape for p in wide_m.transformer.h.parameters() if p.ndim == 2}
                self.assertGreater(len(h_2d), 8)
                self.assertGreaterEqual(torch._dynamo.config.cache_size_limit, len(h_2d) + 8)
            finally:
                torch._dynamo.config.cache_size_limit = saved_limit

            # Verify --freeze-moe-router group zeroing leaves router weights bit-identical across AdamW step
            router_before = [model.transformer.h[i].mlp.router.weight.detach().clone() for i in range(1, cfg.n_layer)]
            router_ids = {id(model.transformer.h[i].mlp.router.weight) for i in range(1, cfg.n_layer)}
            frozen_opt = model.setup_optimizer()
            for grp in frozen_opt.param_groups:
                if all(id(p) in router_ids for p in grp["params"]):
                    grp["lr"] = 0.0
                    grp["initial_lr"] = 0.0
                    grp["weight_decay"] = 0.0
            with patch.object(optim, "adamw_step_fused", optim.adamw_step_fused.__wrapped__), \
                    patch.object(optim, "muon_step_fused", optim.muon_step_fused.__wrapped__):
                frozen_opt.step()
            for i, before in zip(range(1, cfg.n_layer), router_before):
                torch.testing.assert_close(model.transformer.h[i].mlp.router.weight, before, rtol=0, atol=0)

    def test_d01_backward_compat_for_r2_r3_r4_configs_without_upgrade_fields(self):
        cfg = build_model_config(**TINY, vocab_size=64, mlp_type="swiglu", laplacian_heads=3)
        full = asdict(cfg)
        r3_config = {k: v for k, v in full.items() if k not in MODEL_UPGRADE_FIELDS}
        # R3 config has all MODEL_TREATMENT_FIELDS and omits all MODEL_UPGRADE_FIELDS
        self.assertTrue(set(MODEL_TREATMENT_FIELDS) <= r3_config.keys())
        self.assertFalse(set(MODEL_UPGRADE_FIELDS) & r3_config.keys())
        self.assertEqual(_checkpoint_model_config(r3_config), cfg)
        model = provision_model(r3_config, "cpu", 17)
        self.assertEqual(model.config, cfg)
        # Partial upgrade fields alongside treatment fields must be rejected
        partial_upgrade = r3_config | {"attn_gate": "none"}
        with self.assertRaisesRegex(ValueError, "exactly the resolved"):
            provision_model(partial_upgrade, "cpu", 17)
        with self.assertRaisesRegex(ValueError, "checkpoint step/config"):
            _checkpoint_model_config(partial_upgrade)
        # Missing laplacian_heads from R3 config must still be rejected
        missing_lap = {k: v for k, v in r3_config.items() if k != "laplacian_heads"}
        with self.assertRaisesRegex(ValueError, "exactly the resolved"):
            provision_model(missing_lap, "cpu", 17)
        # Partial upgrade fields without MODEL_TREATMENT_FIELDS must also be rejected
        pre_treatment = {k: v for k, v in r3_config.items() if k not in MODEL_TREATMENT_FIELDS}
        self.assertEqual(_checkpoint_model_config(pre_treatment), cfg)
        partial_without_treatment = pre_treatment | {"attn_gate": "none"}
        with self.assertRaisesRegex(ValueError, "exactly the resolved"):
            provision_model(partial_without_treatment, "cpu", 17)
        with self.assertRaisesRegex(ValueError, "checkpoint step/config"):
            _checkpoint_model_config(partial_without_treatment)

    def test_dynamo_cache_limit_covers_adamw_shapes_and_upgrade_edge_cases(self):
        # Composed config where h_2d_shapes <= 8, but AdamW distinct (shape, dtype) > 8
        saved_limit = torch._dynamo.config.cache_size_limit
        try:
            torch._dynamo.config.cache_size_limit = 8
            composed_cfg = build_model_config(
                depth=6, aspect_ratio=32, head_dim=64, n_kv_head=1, max_seq_len=16, vocab_size=64,
                mlp_type="swiglu", mid_depth_read=True, unet_skips=True, v0_residual=True,
                moe_experts=8, moe_top_k=2, moe_shared_width=0, moe_expert_width=64, moe_dense_layer0=False,
            )
            with torch.device("meta"):
                m = GPT(composed_cfg)
            h_2d = {p.shape for p in m.transformer.h.parameters() if p.ndim == 2}
            self.assertLessEqual(len(h_2d), 8)
            self.assertGreater(torch._dynamo.config.cache_size_limit, 8)
            # Even if reset before setup_optimizer(matrix_optimizer="adamw"), setup_optimizer bumps it
            torch._dynamo.config.cache_size_limit = 8
            m.to_empty(device="cpu")
            m.init_weights()
            opt = m.setup_optimizer(matrix_optimizer="adamw")
            adamw_sigs = {(p.shape, p.dtype) for g in opt.param_groups if g["kind"] == "adamw" for p in g["params"]}
            self.assertGreater(len(adamw_sigs), 8)
            self.assertGreaterEqual(torch._dynamo.config.cache_size_limit, len(adamw_sigs) + 8)
        finally:
            torch._dynamo.config.cache_size_limit = saved_limit

        # MoE shared=0, dense0=False, top_k=1 and top_k=E; AttnRes boundary depth=1 N in {1, 2}
        tokenizer = make_tokenizer()
        edge_specs = (
            {"depth": 2, "aspect_ratio": 12, "head_dim": 8, "max_seq_len": 8, "mlp_type": "swiglu",
                 "moe_experts": 4, "moe_top_k": 1, "moe_shared_width": 0, "moe_expert_width": 16, "moe_dense_layer0": False},
            {"depth": 2, "aspect_ratio": 12, "head_dim": 8, "max_seq_len": 8, "mlp_type": "swiglu",
                 "moe_experts": 4, "moe_top_k": 4, "moe_shared_width": 16, "moe_expert_width": 16, "moe_dense_layer0": True},
            {"depth": 1, "aspect_ratio": 24, "head_dim": 8, "max_seq_len": 8, "mlp_type": "swiglu", "attn_res_blocks": 1},
            {"depth": 1, "aspect_ratio": 24, "head_dim": 8, "max_seq_len": 8, "mlp_type": "swiglu", "attn_res_blocks": 2},
        )
        for spec in edge_specs:
            with self.subTest(spec=spec), sdpa_kernel(SDPBackend.MATH):
                cfg = build_model_config(**spec, vocab_size=tokenizer.get_vocab_size())
                m = make_model(cfg, active=True)
                with torch.no_grad():
                    m.lm_head.weight[256:].zero_()
                report = probe_model(m, length=4, tokenizer=tokenizer)
                self.assertEqual(report["status"], "ok", report)
                for phase in report["counts"].values():
                    self.assertEqual(phase["unreconciled_flops"], 0)
                self.assertEqual(report["training"]["absent_gradient_parameters"], 0)
