"""Measure GPT graph FLOPs, attention windows, KV-cache parity, and eval feasibility."""

from __future__ import annotations

import math
import os
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

from ._common import (
    _cpu_offline_imports,
    load_checkpoint_model,
    make_receipt,
    require,
    sha256_file,
    source_revision,
)

_EVAL_BATCH_SIZE = 256
_EVAL_MAX_NEW_TOKENS = 512
_MAX_FEASIBILITY_DECODE_ITERATIONS = 8


def causal_pairs(length: int, keys_including_current: int) -> int:
    """Count attended causal `(query, key)` pairs under a sliding window."""
    width = length if keys_including_current < 0 else min(length, keys_including_current)
    return width * (width + 1) // 2 + (length - width) * width


def _measure_graph(model: Any, call: Any, *, train: bool = False) -> dict[str, Any]:
    """Trace linear projections, attention window compliance, and torch FlopCounterMode."""
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.flop_counter import FlopCounterMode

    projections: list[dict[str, Any]] = []
    attention: list[dict[str, Any]] = []
    sdpa = F.scaled_dot_product_attention
    module_names = {module: name for name, module in model.named_modules() if isinstance(module, nn.Linear)}

    def record_projection(module: nn.Module, args: tuple[Any, ...], _output: Any) -> None:
        inputs = args[0]
        projections.append({
            "module": module_names[module],
            "input_shape": list(inputs.shape),
            "weight_shape": list(module.weight.shape),
            "input_gradient": bool(inputs.requires_grad),
            "weight_gradient": bool(module.weight.requires_grad),
        })

    def record_attention(q: Any, k: Any, v: Any, *args: Any, **kwargs: Any) -> Any:
        slot = len(attention)
        left, right = model.window_sizes[slot] if slot < len(model.window_sizes) else (-1, 0)
        rows, _, queries, _ = q.shape
        keys = k.shape[-2]
        width = left + 1 if left >= 0 else -1
        attention.append({
            "slot": slot,
            "window": [left, right],
            "query_shape": list(q.shape),
            "key_shape": list(k.shape),
            "causal_pairs": rows * causal_pairs(queries, width if width > 0 else keys),
        })
        return sdpa(q, k, v, *args, **kwargs)

    handles = [module.register_forward_hook(record_projection) for module in module_names]
    mode = FlopCounterMode(display=False)
    try:
        with patch.object(F, "scaled_dot_product_attention", record_attention), mode:
            loss_or_logits = call()
            if train:
                loss_or_logits.backward()
    finally:
        for handle in handles:
            handle.remove()

    observed_flops = int(mode.get_total_flops())
    return {
        "observed_flops": observed_flops,
        "projection_count": len(projections),
        "attention_calls": len(attention),
        "projections": projections,
        "attention": attention,
    }


def _check_kv_cache_parity(model: Any, device: Any, seq_len: int) -> dict[str, Any]:
    """Verify full-sequence prefill logits match incremental KV-cache decoding."""
    import torch

    from nanochat.common import COMPUTE_DTYPE
    from nanochat.engine import KVCache

    probe_len = min(seq_len, 12)
    require(probe_len >= 4, "sequence_len must be at least 4 for KV-cache parity")
    generator = torch.Generator(device="cpu").manual_seed(1234)
    tokens = torch.randint(0, model.config.vocab_size, (1, probe_len), generator=generator).to(device)

    with torch.inference_mode():
        dense_logits = model(tokens).float()
        head_dim = model.config.n_embd // model.config.n_head
        cache = KVCache(
            batch_size=1,
            num_heads=model.config.n_kv_head,
            seq_len=probe_len,
            head_dim=head_dim,
            num_layers=model.config.n_layer,
            device=device,
            dtype=COMPUTE_DTYPE,
        )
        prefix = probe_len // 2
        step_logits = [model(tokens[:, :prefix], kv_cache=cache).float()]
        for pos in range(prefix, probe_len):
            step_logits.append(model(tokens[:, pos : pos + 1], kv_cache=cache).float())
        cached_logits = torch.cat(step_logits, dim=1)

    max_abs_diff = float((dense_logits - cached_logits).abs().max().item())
    passed = math.isfinite(max_abs_diff) and max_abs_diff <= 1e-2
    return {"passed": passed, "probe_length": probe_len, "max_abs_diff": max_abs_diff}


def probe_model(model: Any, *, device: Any, seq_len: int, check_train: bool = True) -> dict[str, Any]:
    """Measure forward/train FLOPs against `estimate_flops()` and verify KV-cache parity."""
    import torch

    length = min(seq_len, model.config.sequence_len)
    require(length >= 4, "probe length must be at least 4")
    generator = torch.Generator(device="cpu").manual_seed(42)
    inputs = torch.randint(0, model.config.vocab_size, (1, length), generator=generator).to(device)
    targets = torch.randint(0, model.config.vocab_size, (1, length), generator=generator).to(device)

    model.eval()
    with torch.no_grad():
        fwd = _measure_graph(model, lambda: model(inputs), train=False)

    est_per_token = int(model.estimate_flops())
    train_report: dict[str, Any] | None = None
    reconciled = True
    if check_train:
        with torch.enable_grad():
            model.train()
            model.zero_grad(set_to_none=True)
            tr = _measure_graph(model, lambda: model(inputs, targets=targets), train=True)
            model.zero_grad(set_to_none=True)
            model.eval()
        official_train = est_per_token * length
        rel_err = abs(tr["observed_flops"] - official_train) / max(1, tr["observed_flops"])
        reconciled = rel_err <= 0.05
        train_report = {
            "observed_flops": tr["observed_flops"],
            "official_estimate_flops": official_train,
            "relative_error": round(rel_err, 6),
            "reconciled_within_tolerance": reconciled,
            "projection_count": tr["projection_count"],
            "attention_calls": tr["attention_calls"],
        }

    parity = _check_kv_cache_parity(model, device, length)
    return {
        "model": asdict(model.config),
        "runtime": {"device": str(device), "length": length, "torch_version": torch.__version__},
        "ledger_semantics": {"stage_flops_per_padded_position": est_per_token},
        "counts": {"forward": fwd, "train": train_report},
        "kv_cache_parity": parity,
        "status": "ok" if (reconciled and parity["passed"]) else "failed",
    }


def _run_runtime(args: Any) -> dict[str, Any]:
    """Run the `runtime` diagnostic subcommand."""
    import torch

    from nanochat.gpt import GPT, build_model_config

    device = torch.device(args.device)
    checkpoint_info: dict[str, Any] | None = None
    with ExitStack() as stack:
        if device.type == "cpu":
            stack.enter_context(_cpu_offline_imports())
        else:
            stack.enter_context(patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}))
        if args.checkpoint is not None:
            require(args.metadata is not None, "--checkpoint requires --metadata")
            model, meta = load_checkpoint_model(args.checkpoint, args.metadata, device)
            checkpoint_info = {
                "checkpoint": str(args.checkpoint),
                "metadata": str(args.metadata),
                "meta_sha256": sha256_file(args.metadata),
                "step": meta.get("step"),
            }
        else:
            config = build_model_config(
                vocab_size=args.vocab_size,
                depth=args.depth,
                aspect_ratio=args.aspect_ratio,
                head_dim=args.head_dim,
                max_seq_len=args.max_seq_len,
                window_pattern=args.window_pattern,
                mlp_type=args.mlp_type,
                attn_res_blocks=args.attn_res_blocks,
            )
            model = GPT(config).to(device)
            model.init_weights()
        report = probe_model(model, device=device, seq_len=args.probe_length, check_train=not args.no_train)

    return make_receipt(
        "runtime",
        args.run_id,
        status=report.pop("status"),
        scope="measured_model_graph",
        source_revision=source_revision(),
        checkpoint=checkpoint_info,
        **report,
    )


def _run_eval_feasibility(args: Any) -> dict[str, Any]:
    """Benchmark bounded decode latency and extrapolate 638-item offline eval time."""
    import torch

    from nanochat.common import COMPUTE_DTYPE
    from nanochat.engine import KVCache

    device = torch.device(args.device)
    with ExitStack() as stack:
        if device.type == "cpu":
            stack.enter_context(_cpu_offline_imports())
        else:
            stack.enter_context(patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}))
        model, meta = load_checkpoint_model(args.checkpoint, args.metadata, device)
        batch_size = min(args.batch_size, _EVAL_BATCH_SIZE)
        prompt_len = min(args.prompt_len, model.config.sequence_len - args.decode_steps - 1)
        require(prompt_len >= 1, "prompt_len + decode_steps exceeds model sequence_len")
        decode_steps = min(args.decode_steps, _MAX_FEASIBILITY_DECODE_ITERATIONS)
        head_dim = model.config.n_embd // model.config.n_head
        tokens = torch.randint(0, model.config.vocab_size, (batch_size, prompt_len), device=device)

        with torch.inference_mode():
            cache = KVCache(
                batch_size=batch_size,
                num_heads=model.config.n_kv_head,
                seq_len=prompt_len + decode_steps,
                head_dim=head_dim,
                num_layers=model.config.n_layer,
                device=device,
                dtype=COMPUTE_DTYPE,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = perf_counter()
            logits = model(tokens, kv_cache=cache)
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            for _ in range(decode_steps):
                logits = model(next_tok, kv_cache=cache)
                next_tok = logits[:, -1:, :].argmax(dim=-1)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = perf_counter() - t0

    secs_per_step = elapsed / max(1, decode_steps)
    projected_eval_seconds = secs_per_step * _EVAL_MAX_NEW_TOKENS * math.ceil(638 / batch_size)
    within_budget = projected_eval_seconds < 7200.0
    return make_receipt(
        "eval-feasibility",
        args.run_id,
        status="ok" if within_budget else "failed",
        scope="measured_bounded_decode_projection",
        source_revision=source_revision(),
        checkpoint=str(args.checkpoint),
        metadata_sha256=sha256_file(args.metadata),
        model_step=meta.get("step"),
        workload={"batch_size": batch_size, "prompt_len": prompt_len, "decode_steps": decode_steps},
        elapsed_seconds=round(elapsed, 4),
        projected_eval_seconds=round(projected_eval_seconds, 2),
        within_two_hour_limit=within_budget,
    )


def register(subparsers: Any) -> None:
    """Register `runtime` and `eval-feasibility` subcommands."""
    rt = subparsers.add_parser("runtime", help="measure model FLOPs, attention windows, and KV-cache parity")
    rt.add_argument("--checkpoint", type=Path)
    rt.add_argument("--metadata", type=Path)
    rt.add_argument("--device", default="cpu")
    rt.add_argument("--depth", type=int, default=4)
    rt.add_argument("--aspect-ratio", type=int, default=16)
    rt.add_argument("--head-dim", type=int, default=32)
    rt.add_argument("--max-seq-len", type=int, default=64)
    rt.add_argument("--vocab-size", type=int, default=256)
    rt.add_argument("--window-pattern", default="L")
    rt.add_argument("--mlp-type", default="swiglu")
    rt.add_argument("--attn-res-blocks", type=int, default=0)
    rt.add_argument("--probe-length", type=int, default=16)
    rt.add_argument("--no-train", action="store_true")
    rt.set_defaults(handler=_run_runtime)

    ef = subparsers.add_parser("eval-feasibility", help="project 638-item offline eval wall-time from bounded decode")
    ef.add_argument("--checkpoint", type=Path, required=True)
    ef.add_argument("--metadata", type=Path, required=True)
    ef.add_argument("--device", default="cpu")
    ef.add_argument("--batch-size", type=int, default=16)
    ef.add_argument("--prompt-len", type=int, default=32)
    ef.add_argument("--decode-steps", type=int, default=4)
    ef.set_defaults(handler=_run_eval_feasibility)
