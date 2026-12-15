"""Measure a GPT graph on bounded inputs without stepping an optimizer."""

import json
import math
import os
import stat
import subprocess
import sys
from contextlib import ExitStack, contextmanager, redirect_stdout
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import ClassVar
from unittest.mock import patch

from .decision import _stat_identity, require

_REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATHS = ("scripts", "nanochat", "tasks", "solvers")


def _source_gate(root, revision):
    require(source_revision() == revision, "checkout revision changed after resolving the plan")
    # Check all files under SOURCE_PATHS. Manifests and run logs outside those paths can be dirty.
    changed = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all", "--", *SOURCE_PATHS], cwd=root)
    require(not changed, "launch requires a committed, clean executable source tree")


# The real T1024 short window has left distance 256 (257 retained keys).
# Ragged parity seeds its longer row at length - 2, so observing an omitted
# old key in that row's first measured decode requires length >= 259.
_MAX_PROBE_LENGTH = 259

_EVAL_BATCH_SIZE = 256
_EVAL_MAX_NEW_TOKENS = 512
_MAX_FEASIBILITY_DECODE_ITERATIONS = 8

MODEL_TREATMENT_FIELDS = (
    "rope_base", "qk_norm", "qk_scale", "attn_output_init_std", "mlp_output_init_std", "logit_softcap",
)

MODEL_UPGRADE_FIELDS = (
    "attn_gate",
    "gated_residual",
    "attn_res_blocks",
    "v0_residual",
    "unet_skips",
    "moe_experts",
    "moe_top_k",
    "moe_shared_width",
    "moe_expert_width",
    "moe_dense_layer0",
)


def _resolved_config_fields(config, fields, legacy):
    if not isinstance(config, dict):
        return False
    keys = config.keys()
    if not keys <= fields:
        return False
    treatment_fields = set(MODEL_TREATMENT_FIELDS)
    upgrade_fields = set(MODEL_UPGRADE_FIELDS)
    # Neither treatment_fields nor upgrade_fields may be recorded partially.
    # Older R2/R3/R4 records include the full treatment block while omitting
    # the upgrade block, and pre-treatment records omit the treatment block.
    has_treatment = bool(treatment_fields & keys)
    if has_treatment and not treatment_fields <= keys:
        return False
    has_upgrade = bool(upgrade_fields & keys)
    if has_upgrade and not upgrade_fields <= keys:
        return False
    if has_treatment:
        return keys == (fields if has_upgrade else fields - upgrade_fields)
    required = fields - (legacy | treatment_fields | (set() if has_upgrade else upgrade_fields))
    return required <= keys


def _checkpoint_model_config(config):
    from nanochat.checkpoint_manager import _patch_missing_config_keys
    from nanochat.gpt import GPTConfig

    legacy_defaults = {"window_pattern", "mlp_type", "shared_depth", "mid_depth_read", "full_depth_cycle", "laplacian_heads"}
    if not _resolved_config_fields(config, set(GPTConfig.__dataclass_fields__), legacy_defaults):
        raise ValueError("checkpoint step/config is inconsistent or not fully resolved")
    kwargs = config.copy()
    _patch_missing_config_keys(kwargs)
    return GPTConfig(**kwargs)


def sha256_file(path):
    digest = sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _checked_identity(path):
    info = path.stat()
    require(stat.S_ISREG(info.st_mode), f"expected regular file: {path}")
    return _stat_identity(info)


@contextmanager
def _stable_file(path):
    resolved = path.resolve(strict=True)
    identity = _checked_identity(resolved)
    with path.open("rb") as stream:
        require(_stat_identity(os.fstat(stream.fileno())) == identity, f"file changed while opening: {path}")
        yield stream
        require(_stat_identity(os.fstat(stream.fileno())) == identity and _checked_identity(path) == identity
                and path.resolve(strict=True) == resolved, f"file changed while reading: {path}")


def _file_identity(path):
    return _stat_identity(path.stat())


def _input_identities(paths):
    return {name: _file_identity(path) for name, path in paths.items()}


def fa3_kernel_identity():
    """Fingerprint the loaded stock FA3 package, without searching the kernel cache."""
    import torch

    from nanochat import flash_attention

    interface = flash_attention._fa3
    if not flash_attention.USE_FA3 or interface is None:
        raise ValueError("No loaded native FA3 kernel to fingerprint")
    package = getattr(interface, "__package__", None)
    package_file = getattr(sys.modules.get(package), "__file__", None)
    interface_file = getattr(interface, "__file__", None)
    if not package or not package_file or not interface_file:
        raise ValueError("Cannot locate loaded native FA3 package and wrapper")
    root = Path(package_file).absolute().parent
    artifacts = {Path(package_file).absolute(), Path(interface_file).absolute()}
    if not all(path.is_relative_to(root) for path in artifacts):
        raise ValueError("Loaded native FA3 wrapper is outside its package")
    # The kernels loader imports under metadata.id. Hopper imports its _C
    # extension and the community build imports the versioned extension via
    # _ops; both put the extension in this package's sys.modules namespace.
    for name, module in tuple(sys.modules.items()):
        if name.startswith(package + "."):
            origin = getattr(module, "__file__", None)
            if origin:
                path = Path(origin).absolute()
                if path.is_relative_to(root) and path.suffix in {".py", ".so"}:
                    artifacts.add(path)
    # Also recognize packages registering native ops through torch's loader.
    for origin in torch.ops.loaded_libraries:
        path = Path(origin).absolute()
        if path.is_relative_to(root) and path.suffix == ".so":
            artifacts.add(path)
    if not any(path.suffix == ".so" for path in artifacts):
        raise ValueError("Cannot identify a compiled artifact loaded by FA3")
    # Both supported packages can import this file lazily (head size dispatch).
    config = root / "flash_attn_config.py"
    if config.is_file():
        artifacts.add(config)
    entries = []
    for path in sorted(artifacts):
        if not path.is_file():
            raise ValueError("Loaded FA3 artifact no longer exists")
        before = _file_identity(path)
        content = sha256_file(path)
        if _file_identity(path) != before:
            raise ValueError("Loaded FA3 artifact changed while hashing")
        entries.append((path.relative_to(root).as_posix(), content))
    return sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def source_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def causal_pairs(length, keys_including_current):
    width = length if keys_including_current < 0 else min(length, keys_including_current)
    return width * (width + 1) // 2 + (length - width) * width


def _measure(model, call, *, train=False, cache_starts=None):
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.flop_counter import FlopCounterMode

    projections, attention = [], []
    reference_by_shape, pending_flags = {}, []
    gate_activity = []
    mid_depth_gate = getattr(model, "mid_depth_gate", None)
    sdpa = F.scaled_dot_product_attention

    def record_projection(module, args, output):
        x = args[0]
        projections.append({
            "module": names[module], "input_shape": list(x.shape),
            "weight_shape": list(module.weight.shape), "input_gradient": x.requires_grad,
            "weight_gradient": module.weight.requires_grad,
        })
        if module is mid_depth_gate:
            score = output.detach() * model.mid_depth_gate_scale
            signed = score.tanh()
            gate_activity.append((projections[-1], (
                score.float().square().mean().sqrt(),
                (0.2 * signed).float().square().mean().sqrt(),
                (signed.float().abs() >= 0.95).float().mean(),
            )))

    def record_attention(q, k, v, *args, **kwargs):
        slot = len(attention)
        expected = False
        kept_pairs = None
        if slot < len(model.window_sizes):
            left, right = model.window_sizes[slot]
            rows, _, queries, _ = q.shape
            starts = (0,) * rows if cache_starts is None else tuple(cache_starts)
            dense_keys = max(starts) + queries
            actual_keys = k.shape[-2]
            # Only ordinary one-token decode physically slices the left edge.
            slice_start = (max(0, dense_keys - left - 1)
                           if queries == 1 and rows == 1 and left >= 0 else 0)
            if len(starts) == rows and actual_keys == dense_keys - slice_start:
                key = (left, starts, queries, actual_keys, q.device)
                reference = reference_by_shape.get(key)
                if reference is None:
                    width = left + 1 if left >= 0 else -1
                    kept_pairs = sum(causal_pairs(start + queries, width) - causal_pairs(start, width)
                                     for start in starts)
                    reference = reference_by_shape[key] = [kept_pairs, None]
                kept_pairs = reference[0]
                mask = kwargs.get("attn_mask", args[0] if args else None)
                causal = kwargs.get("is_causal", args[2] if len(args) > 2 else False)
                if right not in (-1, 0):
                    pass
                elif mask is None and not causal:
                    expected = kept_pairs == rows * queries * actual_keys
                elif mask is None and slice_start == 0 and not any(starts):
                    # All-L prefill needs no reference tensor: the independently
                    # specified window is a subset of the implicit causal triangle.
                    expected = kept_pairs == rows * causal_pairs(queries, actual_keys)
                elif mask is None or mask.dtype == torch.bool:
                    if reference[1] is None:
                        keys = torch.arange(slice_start, dense_keys, device=q.device)
                        positions = torch.tensor(starts, device=q.device)[:, None, None]
                        distance = positions + torch.arange(queries, device=q.device)[None, :, None] - keys
                        expected_mask = distance >= 0
                        if left >= 0:
                            expected_mask &= distance <= left
                        reference[1] = expected_mask
                    if mask is None:
                        mask = (torch.arange(queries, device=q.device)[:, None] >=
                                torch.arange(actual_keys, device=q.device))
                    if mask.ndim == 4 and mask.shape[1] == 1:
                        mask = mask[:, 0]
                    pending_flags.append((slot, (mask == reference[1]).all()))
        attention.append({"q": list(q.shape), "k": list(k.shape), "v": list(v.shape),
                          "matches_independent_causal_window": expected, "logical_query_key_pairs": kept_pairs})
        return sdpa(q, k, v, *args, **kwargs)

    names = {module: name for name, module in model.named_modules() if isinstance(module, nn.Linear)}
    with ExitStack() as stack:
        for module in names:
            stack.callback(module.register_forward_hook(record_projection).remove)
        stack.enter_context(patch.object(F, "scaled_dot_product_attention", record_attention))
        with FlopCounterMode(display=False) as counter:
            result = call()
    # One observer-side transfer for this phase. The unchanged SDPA/cache
    # implementation may perform its own position reads during the model call.
    scalars = [flag for _, flag in pending_flags]
    if train:
        loss, finite, absent = result
        scalars.append(loss)
        if finite is not None:
            scalars.append(finite)
    gate_start = len(scalars)
    scalars.extend(value for _, measurements in gate_activity for value in measurements)
    values = torch.stack(scalars).tolist() if scalars else []
    for (slot, _), flag in zip(pending_flags, values):
        attention[slot]["matches_independent_causal_window"] = bool(flag)
    for i, (projection, _) in enumerate(gate_activity):
        score, coefficient, saturation = values[gate_start + 3 * i:gate_start + 3 * (i + 1)]
        projection["mid_depth_read"] = {
            "slot": model.mid_depth_read_layer,
            "normalized_score_rms": score if math.isfinite(score) else None,
            "coefficient_rms": coefficient if math.isfinite(coefficient) else None,
            "saturated_fraction_at_abs_tanh_0_95": saturation if math.isfinite(coefficient) else None,
        }
    if train:
        loss = values[len(pending_flags)]
        result = {"loss": loss if math.isfinite(loss) else None,
                  "finite_gradients": finite is not None and bool(values[len(pending_flags) + 1]),
                  "absent_gradient_parameters": absent}
    projection_flops = sum(
        2 * math.prod(p["input_shape"][:-1]) * math.prod(p["weight_shape"])
        * (1 + int(train and p["input_gradient"]) + int(train and p["weight_gradient"]))
        for p in projections
    )
    attention_flops = sum(
        2 * math.prod(a["q"][:-1]) * a["k"][-2] * (a["q"][-1] + a["v"][-1])
        * (3 if train else 1) for a in attention
    )
    measured = counter.get_total_flops()
    return result, {
        "measured_matmul_flops": measured,
        "operator_flops": {str(op): count for op, count in counter.get_flop_counts().get("Global", {}).items()},
        "shape_projection_flops": projection_flops, "shape_dense_attention_flops": attention_flops,
        "unreconciled_flops": measured - projection_flops - attention_flops,
        "projections": projections, "sdpa_calls": attention,
    }


def _rows_close(actual, expected, atol, rtol):
    import torch

    if actual is None or expected is None:
        return {"ok": actual is expected, "max_abs": None, "state_present": [actual is not None, expected is not None]}
    if actual.shape != expected.shape:
        return {"ok": False, "max_abs": None, "shape_mismatch": [list(actual.shape), list(expected.shape)]}
    if not bool((torch.isfinite(actual) & torch.isfinite(expected)).all()):
        return {"ok": False, "max_abs": None, "nonfinite": True}
    return {"ok": torch.allclose(actual, expected, atol=atol, rtol=rtol),
            "max_abs": float((actual - expected).abs().max())}


class _CacheParity:
    """Observe the math-SDPA path without replacing its writes or attention."""

    def __init__(self, model, capacity):
        cfg = model.config
        self.windows = model.window_sizes
        self.heads = cfg.n_head
        self.kv_heads = cfg.n_kv_head
        self.width = cfg.n_embd // cfg.n_head
        self.capacity = capacity
        self.flags = {}

    @staticmethod
    def shadow(cache):
        import torch

        return tuple(torch.zeros_like(t) for t in (cache.k_cache, cache.v_cache))

    def check(self, name, flag):
        self.flags.setdefault(name, []).append(flag)

    def exact(self, name, actual, expected):
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            self.check(name, False)
        elif actual.numel():
            self.check(name, (actual == expected).all())
        else:
            self.check(name, True)

    def report(self):
        import torch

        checks = {}
        for name, flags in self.flags.items():
            tensors = [flag for flag in flags if not isinstance(flag, bool)]
            checks[name] = {"ok": not any(flag is False for flag in flags)
                                  and (not tensors or bool(torch.stack(tensors).all()))}
        return checks

    def forward(self, model, ids, cache, shadow, starts, *, measure=False):
        import torch
        import torch.nn.functional as F

        from nanochat.flash_attention import flash_attn

        rows, queries = ids.shape
        ends = [start + queries for start in starts]
        self.check("cache_geometry", rows == cache.batch_size == len(starts))
        expected_starts = torch.tensor(starts, dtype=torch.int32, device=ids.device)
        expected_cache_shape = (len(self.windows), rows, self.capacity, self.kv_heads, self.width)
        layer = 0
        native = flash_attn.flash_attn_with_kvcache
        geometry = {}

        def observe(q, k_cache, v_cache, *, k, v, cache_seqlens, causal, window_size, ragged):
            nonlocal layer
            slot = layer
            layer += 1
            if slot >= len(self.windows):
                return native(q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens,
                              causal=causal, window_size=window_size, ragged=ragged)

            left, right = self.windows[slot]
            self.check("cache_geometry", causal and right in (-1, 0) and window_size == (left, right)
                       and ragged == cache.ragged)
            if left not in geometry:
                # Absolute positions from the test's schedule, not the forwarded offsets.
                first = (max(0, ends[0] - left - 1) if not cache.ragged and queries == 1 and left >= 0 else 0)
                keys = torch.arange(first, max(ends), device=ids.device)
                distances = expected_starts[:, None, None] + (
                    torch.arange(queries, device=ids.device)[None, :, None] - keys)
                mask = distances >= 0
                if left >= 0:
                    mask &= distances <= left
                geometry[left] = first, mask[:, None]
            first, expected_mask = geometry[left]
            self.exact("cache_offsets", cache_seqlens, expected_starts)
            self.check("cache_geometry", q.shape == (rows, queries, self.heads, self.width))
            for projected, reference in zip((k, v), shadow):
                expected_shape = (rows, queries, self.kv_heads, self.width)
                valid = projected is not None and projected.shape == expected_shape and projected.dtype == reference.dtype
                self.check("cache_geometry", valid)
                if valid:
                    for row, (start, end) in enumerate(zip(starts, ends)):
                        reference[slot, row, start:end].copy_(projected[row])

            sdpa = F.scaled_dot_product_attention
            calls = 0

            def observe_sdpa(aq, ak, av, *args, **kwargs):
                nonlocal calls
                calls += 1
                self.exact("attended_queries", aq, q.transpose(1, 2))
                for name, actual, reference in zip(("attended_k", "attended_v"), (ak, av), shadow):
                    self.exact(name, actual, reference[slot, :, first:max(ends)].transpose(1, 2))
                mask = kwargs.get("attn_mask", args[0] if args else None)
                is_causal = kwargs.get("is_causal", args[2] if len(args) > 2 else False)
                if mask is None:
                    mask = (torch.ones_like(expected_mask) if not is_causal
                            else torch.ones_like(expected_mask).tril())
                elif is_causal or mask.dtype != torch.bool:
                    self.check("attended_positions", False)
                try:
                    # The stock mask is either shared across heads or implicit.
                    mask = torch.broadcast_to(mask, expected_mask.shape)
                except RuntimeError:
                    self.check("attended_positions", False)
                else:
                    self.exact("attended_positions", mask, expected_mask)
                return sdpa(aq, ak, av, *args, **kwargs)

            with patch.object(F, "scaled_dot_product_attention", observe_sdpa):
                result = native(q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens,
                                causal=causal, window_size=window_size, ragged=ragged)
            self.check("attention_calls", calls == 1)
            return result

        with patch.object(flash_attn, "flash_attn_with_kvcache", observe):
            if measure:
                result = _measure(model, lambda: model(ids, kv_cache=cache), cache_starts=starts)
            else:
                result = model(ids, kv_cache=cache)
        self.check("attention_calls", layer == len(self.windows))
        for suffix, actual, reference in zip(("k", "v"), (cache.k_cache, cache.v_cache), shadow):
            self.check("cache_geometry", actual.shape == reference.shape == expected_cache_shape
                       and actual.dtype == reference.dtype)
            for row, (start, end) in enumerate(zip(starts, ends)):
                self.exact(f"past_{suffix}", actual[:, row, :start], reference[:, row, :start])
                self.exact(f"written_{suffix}", actual[:, row, start:end], reference[:, row, start:end])
                self.exact(f"untouched_{suffix}", actual[:, row, end:], reference[:, row, end:])
        return result

    def prefill_row(self, cache, shadow, source, source_shadow, row, length):
        cache.prefill_rows(source, row, row + 1)
        for suffix, actual, reference, before in zip(
            ("k", "v"), (cache.k_cache, cache.v_cache), shadow, source_shadow
        ):
            reference[:, row, :length].copy_(before[:, 0, :length])
            self.exact(f"transferred_{suffix}", actual, reference)


def _cross_shape_kv(actual, expected, atol, rtol):
    # Preserve the old comparison as numerical evidence, not a storage check.
    # Even identical BF16 operands may dispatch GEMV in decode and GEMM in
    # prefill; residual layers, normalization, and rotary can amplify drift.
    result = _rows_close(actual.float(), expected.float(), atol, rtol)
    result["within_logit_tolerance"] = result.pop("ok")
    return result


def _parity(model, ids, make_cache, atol, rtol):
    import torch

    n = ids.shape[1]
    ordinary = make_cache(1)
    ordinary_integrity = _CacheParity(model, n)
    ordinary_shadow = ordinary_integrity.shadow(ordinary)
    expected = model(ids)
    changed = ids.clone()
    split = n // 2
    changed[:, split:] = (changed[:, split:] + 1) % model.config.vocab_size
    future = _rows_close(model(changed)[:, :split], expected[:, :split], atol, rtol)
    # Read back one table of four scalars per cached position instead of a
    # second sequence of vocabulary logits.
    step_checks = []
    shape_mismatches = {}
    for i in range(n):
        logits = ordinary_integrity.forward(model, ids[:, i:i+1], ordinary, ordinary_shadow, [i])
        ref = expected[:, i:i+1]
        position_ok = (ordinary.cache_seqlens == i+1).all()
        if logits.shape != ref.shape:
            shape_mismatches[i] = [list(logits.shape), list(ref.shape)]
            step_checks.append(torch.stack((position_ok, position_ok, position_ok, position_ok)).to(torch.float32))
            continue
        finite = (logits.isfinite() & ref.isfinite()).all()
        residual = (logits - ref).abs_()
        close = (residual <= atol + rtol * ref.abs()).all()
        step_checks.append(torch.stack((position_ok, finite, close, residual.max())))
    prefix_checks = []
    for i, (position_ok, finite, close, error) in enumerate(torch.stack(step_checks).tolist()):
        if not position_ok:
            raise ValueError(f"ordinary cache position did not advance to {i+1}")
        if i in shape_mismatches:
            prefix_checks.append({"ok": False, "max_abs": None, "shape_mismatch": shape_mismatches[i]})
        elif not finite:
            prefix_checks.append({"ok": False, "max_abs": None, "nonfinite": True})
        else:
            prefix_checks.append({"ok": bool(close), "max_abs": error})
    first_mismatch = next((i for i, check in enumerate(prefix_checks, 1) if not check["ok"]), None)
    incomplete = next((check for check in prefix_checks if check["max_abs"] is None), None)
    all_prefixes = (dict(incomplete) if incomplete is not None else
                    {"ok": first_mismatch is None, "max_abs": max(check["max_abs"] for check in prefix_checks)})
    if first_mismatch is not None:
        all_prefixes["first_mismatch_position"] = first_mismatch
    reference = make_cache(1)
    reference_shadow = ordinary_integrity.shadow(reference)
    cached_prefill = _rows_close(
        ordinary_integrity.forward(model, ids, reference, reference_shadow, [0]), expected, atol, rtol
    )
    compare = lambda a, b: _rows_close(a, b, atol, rtol)
    extras = {
        "uncached_one_token": {"status": "not_observed",
                               "reason": "stock GPT requires T>1 for uncached forward; compare the cached one-token prompt to the full-prefix first logits instead"},
        "chunked_prefill_across_existing_prefix": {"status": "not_observed",
                                                   "reason": "stock Engine uses one prefill then one-token continuations; chunked reuse is not a stock cache contract"},
    }
    checks = {
        "causality": future,
        "cached_prefill": cached_prefill,
        "one_token_prompt_and_all_decode_prefixes": all_prefixes,
        "one_token_prompt_logits": prefix_checks[0],
        "ordinary_previous_embedding": compare(ordinary.prev_embedding, reference.prev_embedding),
    }
    raw_ordinary = {name: _cross_shape_kv(a, b, atol, rtol) for name, a, b in (
        ("k", ordinary.k_cache, reference.k_cache), ("v", ordinary.v_cache, reference.v_cache),
    )}
    checks["ordinary_final_kv_comparable"] = {"ok": all(c["max_abs"] is not None for c in raw_ordinary.values())}
    if reference.cache_seqlens.tolist() != [n]:
        raise ValueError("ordinary prefill cache position differs from prompt length")
    ragged = make_cache(2, ragged=True)
    ragged_integrity = _CacheParity(model, n)
    ragged_shadow = ragged_integrity.shadow(ragged)
    raw_ragged = []
    sequences = (ids, (ids + 1) % model.config.vocab_size)
    ragged_checks = []
    ragged_counts = None
    for order in ((1, n-2), (n-2, 1)):
        ragged.reset()
        if ragged.prev_embedding is not None or ragged.cache_seqlens.tolist() != [0, 0]:
            raise ValueError("ragged cache did not reset positions and previous embedding")
        for row, length in enumerate(order):
            individual = make_cache(1)
            individual_shadow = ragged_integrity.shadow(individual)
            ragged_integrity.forward(model, sequences[row][:, :length], individual, individual_shadow, [0])
            ragged_integrity.prefill_row(ragged, ragged_shadow, individual, individual_shadow, row, length)
        if ragged.cache_seqlens.tolist() != list(order):
            raise ValueError("ragged cache row positions differ after prefill")
        for offset in (1, 2):
            positions = [length + offset for length in order]
            x = torch.cat([seq[:, pos-1:pos] for seq, pos in zip(sequences, positions)])
            starts = [pos - 1 for pos in positions]
            if ragged_counts is None:
                output, ragged_counts = ragged_integrity.forward(
                    model, x, ragged, ragged_shadow, starts, measure=True
                )
            else:
                output = ragged_integrity.forward(model, x, ragged, ragged_shadow, starts)
            if ragged.cache_seqlens.tolist() != positions:
                raise ValueError("ragged decode did not advance both rows")
            for row, (seq, pos) in enumerate(zip(sequences, positions)):
                individual = make_cache(1)
                individual_shadow = ragged_integrity.shadow(individual)
                independent = ragged_integrity.forward(model, seq[:, :pos], individual, individual_shadow, [0])
                raw = {name: _cross_shape_kv(a[:, row:row+1, :pos], b[:, :, :pos], atol, rtol)
                       for name, a, b in (("k", ragged.k_cache, individual.k_cache),
                                         ("v", ragged.v_cache, individual.v_cache))}
                row_checks = {
                    "logits": compare(output[row:row+1, -1], independent[:, -1]),
                    "kv_comparable": {"ok": all(c["max_abs"] is not None for c in raw.values())},
                    "previous_embedding": compare(None if ragged.prev_embedding is None else ragged.prev_embedding[row:row+1],
                                                  individual.prev_embedding),
                }
                where = {"prefill_order": list(order), "row": row, "position": pos}
                ragged_checks.append({**where, "checks": row_checks})
                raw_ragged.append({**where, **raw})
    ordinary.reset()
    checks["ordinary_reset"] = {"ok": ordinary.prev_embedding is None and ordinary.cache_seqlens.tolist() == [0]}
    checks["ordinary_reused_after_reset"] = compare(
        ordinary_integrity.forward(model, ids, ordinary, ordinary_shadow, [0]), expected
    )
    return {"ordinary": checks, "ragged": ragged_checks, "cache_shape": list(ordinary.k_cache.shape),
            "cache_integrity": {"ordinary": ordinary_integrity.report(), "ragged": ragged_integrity.report()},
            "cross_shape_kv": {"numeric_qualification": "unverified", "ordinary": raw_ordinary, "ragged": raw_ragged},
            "last_ragged_positions": ragged.cache_seqlens.tolist(), "additional_model_paths": extras}, ragged_counts


def _engine_parity(model, tokenizer, ids, *, greedy_only=False):
    import torch

    from nanochat import engine
    from nanochat.compute import generation_flops

    runner = engine.Engine(model, tokenizer)
    special = tokenizer.encode_special
    bos, end = tokenizer.get_bos_token_id(), special("<|assistant_end|>")
    prompts = [[bos], [bos] + ids[0, :2].tolist()]
    caps = [1, 2]

    def generate_multi(max_tokens):
        forward = model.forward
        physical_rows = []
        consumed_columns = []

        def observe(ids, *args, **kwargs):
            cache = kwargs.get("kv_cache")
            if cache is not None and cache.ragged:
                physical_rows.append(ids.shape[0] * ids.shape[1])
                consumed_columns.append(ids)
            return forward(ids, *args, **kwargs)

        with patch.object(model, "forward", observe):
            result, steps = runner.generate_multi(prompts, max_tokens=max_tokens, temperature=0)
        return result, steps, physical_rows, consumed_columns

    def compare():
        expected, tokens, lengths, masks = [], [], [], []
        for prompt, cap in zip(prompts, caps):
            columns = list(runner.generate(prompt, max_tokens=cap, temperature=0))
            expected.append([[col[0] for col, _ in columns if col[0] not in (end, bos)]])
            tokens.append([col[0] for col, _ in columns])
            lengths.append(len(columns))
            masks.append([mask[0] for _, mask in columns])
        actual, steps, rows, columns = generate_multi(caps)
        consumed = torch.cat(columns, dim=1).tolist() if columns else []
        token_match = [row[:n] for row, n in zip(consumed, steps)] == tokens
        return {"ok": (actual, steps) == (expected, lengths) and rows == [len(prompts)] * max(steps) and token_match,
                "active_tokens_match_including_terminals": token_match,
                "logical_columns": steps, "physical_ragged_decode_rows": sum(rows),
                "logical_decode_rows": sum(steps),
                "logical_generation_flops": sum(generation_flops(model, len(prompt), 1, n)
                                                 for prompt, n in zip(prompts, steps)),
                "streaming_forced_columns": [mask.count(0) for mask in masks],
                "results": actual}

    greedy = compare()
    if greedy_only:
        return greedy
    # Script the token choices to test both terminal IDs and a safe constant
    # calculator expression. The engine still runs every model forward.
    py_start, py_end = special("<|python_start|>"), special("<|python_end|>")
    output_start, output_end = special("<|output_start|>"), special("<|output_end|>")
    expression, answer = tokenizer.encode("1+1"), tokenizer.encode("2")
    if not expression or tokenizer.decode(expression) != "1+1" or len(expression) + len(answer) > 12:
        return {"greedy": greedy, "scripted_tool_and_terminals": None}
    first = [py_start, *expression, py_end, *([bos] * (len(answer) + 2)), end]
    second = [bos]

    def run_script(multi):
        script = iter([first[0], second[0], *first[1:]] if multi else [*first, *second])
        def choose(logits, *_args, **_kwargs):
            return torch.full((logits.shape[0], 1), next(script), device=logits.device, dtype=torch.long)
        with patch.object(engine, "sample_next_token", choose):
            return (generate_multi([len(first), 2]) if multi else
                    [list(runner.generate(p, max_tokens=cap, temperature=0))
                     for p, cap in zip(prompts, (len(first), 2))])

    streaming = run_script(False)
    result, steps, physical_rows, _ = run_script(True)
    tool_tokens = [py_start, *expression, py_end, output_start, *answer, output_end]
    expected_masks = [1] * (len(expression) + 2) + [0] * (len(answer) + 2) + [1]
    scripted = {
        "ok": (result == [[tool_tokens], [[]]] and steps == [len(first), 1]
               and [col[0] for col, _ in streaming[0]] == [*tool_tokens, end]
               and [mask[0] for _, mask in streaming[0]] == expected_masks
               and [col[0] for col, _ in streaming[1]] == [bos]
               and physical_rows == [len(prompts)] * max(steps)),
        "logical_columns": steps, "forced_columns": expected_masks.count(0),
        "physical_ragged_decode_rows": sum(physical_rows),
    }
    return {"greedy": greedy, "scripted_tool_and_terminals": scripted}


def probe_model(model, *, length=16, tokenizer=None, tolerance=0.05, seed=42):
    """Probe a materialized GPT-compatible graph and preserve its training mode and .grad fields."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from nanochat import flash_attention
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.compute import train_flops
    from nanochat.engine import KVCache

    cfg = model.config
    if not 4 <= length <= min(cfg.sequence_len, _MAX_PROBE_LENGTH):
        raise ValueError(f"length must be in [4, min(model context, {_MAX_PROBE_LENGTH})]")
    if not 0 < tolerance <= 0.05:
        raise ValueError("FLOP tolerance must be positive and at most 0.05")
    device = model.get_device()
    ids = torch.randint(cfg.vocab_size, (1, length), device=device,
                        generator=torch.Generator(device=device).manual_seed(seed))
    width = cfg.n_embd // cfg.n_head
    def make_cache(batch, ragged=False):
        return KVCache(batch_size=batch, num_heads=cfg.n_kv_head, seq_len=length, head_dim=width,
                       num_layers=cfg.n_layer, device=device, dtype=COMPUTE_DTYPE, ragged=ragged)
    atol, rtol = (2e-5, 2e-4) if COMPUTE_DTYPE == torch.float32 else (2e-3, 2e-2)
    saved_modes = {module: module.training for module in model.modules()}
    params = tuple(p for p in model.parameters() if p.requires_grad)
    context = length // 2 + 1
    def backward():
        loss = model(ids, ids.roll(-1, dims=1))
        gradients = torch.autograd.grad(loss, params, allow_unused=True)
        finite = [torch.isfinite(grad).all() for grad in gradients if grad is not None]
        return loss.detach(), torch.stack(finite).all() if finite else None, sum(g is None for g in gradients)
    try:
        with patch.object(flash_attention, "USE_FA3", False), sdpa_kernel(SDPBackend.MATH):
            model.train()
            with torch.enable_grad():
                training, train = _measure(model, backward, train=True)
            model.eval()
            with torch.inference_mode():
                _, prefill = _measure(model, lambda: model(ids))
                cache = make_cache(1)
                model(ids[:, :context-1], kv_cache=cache)
                _, decode = _measure(model, lambda: model(ids[:, context-1:context], kv_cache=cache),
                                     cache_starts=[context-1])
                parity, ragged = _parity(model, ids, make_cache, atol, rtol)
                parity["engine"] = _engine_parity(model, tokenizer, ids) if tokenizer is not None else None
        if tokenizer is not None:
            with torch.inference_mode():
                parity["engine"]["native_greedy"] = _engine_parity(model, tokenizer, ids, greedy_only=True)
    finally:
        for module, was_training in saved_modes.items():
            module.training = was_training
    windows = [left for left, _ in model.window_sizes]
    # Independently convert native left distances to ledger key limits. The
    # long-window convention stays capped at the model context.
    key_limits = [left + (0 <= left < cfg.sequence_len) for left in windows]
    qkav = 4 * cfg.n_head * width
    prefill_logical = qkav * sum(causal_pairs(length, keys) for keys in key_limits)
    decode_logical = qkav * sum(context if keys < 0 else min(context, keys) for keys in key_limits)
    train["official_estimate_flops"] = train_flops(model, length)
    train["short_shape_reconciled_estimate_flops"] = (train["official_estimate_flops"]
        - 3 * qkav * length * sum(cfg.sequence_len if keys < 0 else min(cfg.sequence_len, keys) for keys in key_limits)
        + train["shape_dense_attention_flops"])
    prefill["official_estimate_flops"] = model.estimate_prefill_flops(length)
    prefill["short_shape_reconciled_estimate_flops"] = (prefill["official_estimate_flops"]
        - prefill_logical + prefill["shape_dense_attention_flops"])
    decode["official_estimate_flops"] = model.estimate_decode_flops(context)
    decode["short_shape_reconciled_estimate_flops"] = (decode["official_estimate_flops"]
        - decode_logical + decode["shape_dense_attention_flops"])
    prefill["logical_attention_flops_including_current"] = prefill_logical
    decode["logical_attention_flops_including_current"] = decode_logical
    counts = {"train": train, "prefill": prefill, "decode": decode, "ragged_decode": ragged}
    for count in counts.values():
        total = count["measured_matmul_flops"]
        for name, estimate in (("official", "official_estimate_flops"), ("reconciled", "short_shape_reconciled_estimate_flops")):
            if estimate in count:
                error = (count[estimate] - total) / total if total > 0 else None
                count[f"{name}_relative_error"] = error
                count[f"{name}_within_tolerance"] = error is not None and abs(error) <= tolerance
    missed_windows = sorted({w for w in windows if 0 <= w < cfg.sequence_len and w + 2 > length})
    ordinary_ok = all(c["ok"] for c in parity["ordinary"].values())
    ragged_ok = all(c["ok"] for row in parity["ragged"] for c in row["checks"].values())
    integrity_ok = all(c["ok"] for checks in parity["cache_integrity"].values() for c in checks.values())
    engine = parity["engine"]
    ok = (ordinary_ok and ragged_ok and integrity_ok and training["loss"] is not None and training["finite_gradients"]
          and all(c["unreconciled_flops"] == 0 and c["measured_matmul_flops"] > 0
                  and len(c["sdpa_calls"]) == len(windows)
                  and all(a["matches_independent_causal_window"] for a in c["sdpa_calls"])
                  for c in counts.values())
          and all(c.get("reconciled_within_tolerance", True) for c in counts.values())
          and (engine is None or all(c is None or c["ok"] for c in engine.values())))
    comparable_course = length == cfg.sequence_len and all(w < 0 or w >= length for w in windows)
    if comparable_course:
        ok &= all(c.get("official_within_tolerance", True) for c in counts.values())
    limits = []
    if engine is None:
        limits.append("Engine generation not observed without a matching tokenizer")
    elif engine["scripted_tool_and_terminals"] is None:
        limits.append("Tokenizer did not produce the bounded, exactly round-tripped synthetic calculator expression")
    if missed_windows:
        limits.append("Some short-window edges are beyond the bounded probe")
    scaling_params = model.num_scaling_params()
    return {
        "status": "failed" if not ok else "partial" if limits else "ok", "limits": limits,
        "model": {"type": f"{type(model).__module__}.{type(model).__qualname__}", "config": asdict(cfg),
                  "windows_left_distance": windows, "unobserved_short_window_edges": missed_windows,
                  "physical_block_modules": len(set(model.block_sources)) if hasattr(model, "block_sources") else
                  len(model.transformer.h) if hasattr(model, "transformer") and hasattr(model.transformer, "h") else None,
                  "block_projection_sources": list(model.block_sources) if hasattr(model, "block_sources") else None,
                  "logical_attention_calls": len(prefill["sdpa_calls"]), "head_dim": width,
                  "scaling_parameters": scaling_params["transformer_matrices"] + scaling_params["lm_head"],
                  "parameters": sum(p.numel() for p in model.parameters()),
                  "official_matmul_parameters": model.num_matmul_params(),
                  "prefill_multiply_active_weight_uses_per_position": prefill["shape_projection_flops"] / (2 * length)},
        "runtime": {"device": str(device), "dtype": str(COMPUTE_DTYPE), "torch": str(torch.__version__),
                    "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    "cuda_compute_capability": torch.cuda.get_device_capability(device) if device.type == "cuda" else None,
                    "backend": "math SDPA", "seed": seed, "length": length, "decode_context": context,
                    "native_engine_backend": (None if engine is None else
                                              "FA3" if flash_attention.USE_FA3 else "automatic SDPA"),
                    "flop_tolerance": tolerance, "logit_atol": atol, "logit_rtol": rtol},
        "counts": counts, "training": training, "parity": parity,
        "ledger_semantics": {"stage_flops_per_padded_position": model.estimate_flops(),
            "course_budget_flops": 3 * 10**18, "direct_course_checker_shape": comparable_course,
            "position_denominator": "global rows per update × actual stage context × completed forward/backward loop steps (including masked, padded and scaler-skipped positions)",
            "rollout_denominator": "one prefill per prompt plus each prompt's active columns × sample rows; physical ragged work can include idle rows and dense masked keys",
            "not_accounted_by_matmul_counter": ["elementwise ops", "embedding lookups", "memory traffic", "optimizer work"],
            "reconciliation": "Short-shape comparison substitutes separately recorded dense attention work for the ledger attention term. Local windows count the current key as well as keys within the left radius; training uses the maximum retained width, while prefill and decode count causal pairs.",
            "excluded_from_chosen_lineage": ["exploration", "data-selection FLOPs", "evaluation", "wall time"]},
    }


def provision_model(config, device, seed):
    """Initialize the exact training graph, then activate weights that expose cache errors."""
    import torch

    from nanochat.gpt import GPT, GPTConfig

    fields = set(GPTConfig.__dataclass_fields__)
    if not _resolved_config_fields(config, fields, {"full_depth_cycle", "laplacian_heads"}):
        raise ValueError("config must contain exactly the resolved GPTConfig fields")
    cfg = GPTConfig(**config)
    fields = (cfg.sequence_len, cfg.vocab_size, cfg.n_layer, cfg.n_head, cfg.n_kv_head, cfg.n_embd)
    if any(type(value) is not int or value <= 0 for value in fields):
        raise ValueError("resolved GPTConfig dimensions must be positive integers")
    device = torch.device(device)
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            torch.cuda.default_generators[cuda_devices[0]].manual_seed(seed)
        with torch.device("meta"):
            model = GPT(cfg)
        model.to_empty(device=device)
        model.init_weights()
        with torch.no_grad():
            # Fresh zero outputs can hide attention and smear cache bugs.
            # Perturb only the weights this function initializes.
            for block in model.transformer.h:
                if hasattr(block.attn, "c_proj"):
                    block.attn.c_proj.weight.normal_(std=0.25 / math.sqrt(cfg.n_embd))
            model.smear_lambda.fill_(0.5)
    return model


@contextmanager
def _checkpoint_snapshot(spec):
    from nanochat.checkpoint_manager import checkpoint_dir_of
    from nanochat.common import get_base_dir

    stage, separator, rest = spec.partition(":")
    tag, _, step_string = rest.rpartition(":")
    if not separator or stage not in {"base", "sft", "rl"} or not tag or Path(tag).name != tag or tag in {".", ".."} or not step_string.isdecimal():
        raise ValueError("checkpoint must be an explicit STAGE:TAG:STEP")
    step = int(step_string)
    root = Path(checkpoint_dir_of(stage, tag))
    meta_path, model_path = root / f"meta_{step:06d}.json", root / f"model_{step:06d}.pt"
    inputs = {"meta_sha256": meta_path, "weights": model_path,
              "tokenizer_sha256": Path(get_base_dir()) / "tokenizer/tokenizer.pkl"}
    identities = _input_identities(inputs)
    meta_bytes = meta_path.read_bytes()
    metadata = json.loads(meta_bytes)
    ledger_stages = metadata.get("compute_ledger", {}).get("stages", [])
    terminal = ledger_stages[-1] if ledger_stages else {}
    metadata_step = metadata.get("step")
    if stage == "rl" and "step" not in metadata and terminal.get("stage") == "rl" and terminal.get("model_tag") == tag:
        metadata_step = terminal.get("step")
    if type(metadata_step) is not int or metadata_step != step:
        raise ValueError("checkpoint step/config is inconsistent or not fully resolved")
    config = metadata["model_config"]
    cfg = _checkpoint_model_config(config)
    checkpoint = {"stage": stage, "tag": tag, "step": step, "meta_sha256": sha256(meta_bytes).hexdigest(),
                  "compute_ledger": metadata.get("compute_ledger"),
                  "layout": {key: metadata.get(key) for key in ("max_seq_len", "batch_size", "device_batch_size", "total_batch_size")}}
    yield root, config, cfg, inputs, checkpoint
    if _input_identities(inputs) != identities:
        raise ValueError("Checkpoint or tokenizer changed while sealing the loaded graph")


def _checkpoint_digests(checkpoint, *, tokenizer_sha256, expected):
    digests = {"meta_sha256": checkpoint["meta_sha256"], "tokenizer_sha256": tokenizer_sha256}
    if expected is not None and digests != expected:
        raise ValueError("Checkpoint or tokenizer digest differs from the expected pins")
    checkpoint.update(digests)


def _load_runtime_checkpoint(spec, device, *, validate_config=None, expected_digests=None):
    from nanochat.checkpoint_manager import build_model

    with _checkpoint_snapshot(spec) as (root, config, cfg, paths, checkpoint):
        if validate_config is not None:
            validate_config(config)
        _checkpoint_digests(checkpoint, tokenizer_sha256=sha256_file(paths["tokenizer_sha256"]),
                            expected=expected_digests)
        with redirect_stdout(sys.stderr):
            model, tokenizer, _ = build_model(root, checkpoint["step"], device, phase="eval")
    if asdict(model.config) != asdict(cfg):
        raise ValueError("Loaded graph differs from the recorded checkpoint configuration")
    return model, tokenizer, checkpoint


def _assign_checkpoint_weights(stream, config, device):
    """Materialize only saved parameters and regenerate the nonpersistent rotary cache."""
    import torch

    from nanochat.checkpoint_manager import _patch_missing_keys
    from nanochat.gpt import COMPUTE_DTYPE, GPT, _validate_qk_scale

    # Strict assign skips init_weights, so enforce the same materialized dtype check.
    _validate_qk_scale(config.qk_scale, COMPUTE_DTYPE)

    weights = torch.load(stream, map_location=device, weights_only=True)
    weights = {key.removeprefix("_orig_mod."): value.float() if device.type in {"cpu", "mps"} and value.dtype == torch.bfloat16
               else value for key, value in weights.items()}
    with torch.device(device):
        _patch_missing_keys(weights, config)
    with torch.device("meta"):
        model = GPT(config)
    model.load_state_dict(weights, strict=True, assign=True)
    if config.rope_base is not None:
        model.cos, model.sin = model._precompute_rotary_embeddings(model.rotary_seq_len, config.n_embd // config.n_head)
    return model.eval()


def _load_pinned_diagnostic_checkpoint(spec, device, *, expected_digests):
    import pickle

    from nanochat.tokenizer import RustBPETokenizer

    if expected_digests is None:
        raise ValueError("diagnostic checkpoints require explicit digest pins")

    with _checkpoint_snapshot(spec) as (_, _, cfg, paths, checkpoint):
        with _stable_file(paths["tokenizer_sha256"]) as stream:
            tokenizer_bytes = stream.read()
        _checkpoint_digests(checkpoint, tokenizer_sha256=sha256(tokenizer_bytes).hexdigest(), expected=expected_digests)
        tokenizer = RustBPETokenizer(pickle.loads(tokenizer_bytes), "<|bos|>")
        if tokenizer.get_vocab_size() != cfg.vocab_size:
            raise ValueError("Tokenizer vocabulary size does not match checkpoint configuration")
        with _stable_file(paths["weights"]) as weights, redirect_stdout(sys.stderr):
            model = _assign_checkpoint_weights(weights, cfg, device)
    return model, checkpoint


def _run(args):
    import torch

    from nanochat.tokenizer import RustBPETokenizer

    device = torch.device(args.device)
    checkpoint = None
    tokenizer = None
    if args.checkpoint:
        if args.tokenizer_dir:
            raise ValueError("a cached checkpoint must use the fixed cache tokenizer")
        model, tokenizer, checkpoint = _load_runtime_checkpoint(args.checkpoint, device)
        origin = {"type": "official_strict_checkpoint_load"}
    else:
        config_bytes = Path(args.config).read_bytes()
        config = json.loads(config_bytes)
        with redirect_stdout(sys.stderr):
            model = provision_model(config, device, args.seed)
        tokenizer_sha = None
        if args.tokenizer_dir:
            path = Path(args.tokenizer_dir) / "tokenizer.pkl"
            identity = _file_identity(path)
            tokenizer_sha = sha256_file(path)
            tokenizer = RustBPETokenizer.from_directory(args.tokenizer_dir)
            if _file_identity(path) != identity:
                raise ValueError("Tokenizer changed while sealing the provisioned graph")
            if tokenizer.get_vocab_size() != model.config.vocab_size:
                raise ValueError("tokenizer vocabulary does not match resolved model config")
        origin = {"type": "resolved_config_provisioned_attention_and_smear_exercised",
                  "config_sha256": sha256(config_bytes).hexdigest(), "tokenizer_sha256": tokenizer_sha}
    length = args.length if args.length is not None else min(16, model.config.sequence_len)
    result = probe_model(model, length=length, tokenizer=tokenizer, tolerance=args.tolerance, seed=args.seed)
    return {"schema_version": 1, "tool": "runtime", "run_id": args.run_id,
            "source_revision": source_revision(), "scope": "measured bounded math-SDPA graph probe",
            "checkpoint": checkpoint, "origin": origin, **result}


class _FeasibilityTokenizer:
    """Reserved engine IDs; the probe never tokenizes strings or returns generated text."""
    specials: ClassVar[dict[str, int]] = {f"<|{name}|>": i for i, name in enumerate(
        ("bos", "assistant_end", "python_start", "python_end", "output_start", "output_end"))}

    def encode_special(self, name):
        return self.specials[name]

    def get_bos_token_id(self):
        return self.specials["<|bos|>"]


def _eval_workload(groups, iterations):
    if not 1 <= iterations <= _MAX_FEASIBILITY_DECODE_ITERATIONS:
        raise ValueError(f"--decode-iterations must be in [1, {_MAX_FEASIBILITY_DECODE_ITERATIONS}]")
    if (any(rows < 1 or prompt < 1 or not 1 <= allowance <= _EVAL_MAX_NEW_TOKENS
            for rows, prompt, allowance in groups)
            or sum(rows for rows, _, _ in groups) != _EVAL_BATCH_SIZE
            or len({prompt for _, prompt, _ in groups}) < 2):
        raise ValueError("groups must describe 256 rows of mixed positive prompt lengths and allowances in [1, 512]")
    longest_prompt = max(prompt for _, prompt, _ in groups)
    largest_allowance = max(allowance for _, _, allowance in groups)
    if iterations > largest_allowance:
        raise ValueError("decode iterations exceed every row's allowance")
    return {"batch_size": _EVAL_BATCH_SIZE, "num_samples": 1,
            "groups": [{"rows": rows, "prompt_tokens": prompt, "output_allowance": allowance}
                       for rows, prompt, allowance in groups],
            "decode_iterations": iterations,
            "dense_cache_sequence_len": longest_prompt + largest_allowance + 1}


def _validate_eval_context(workload, config):
    from nanochat.compute import INFERENCE_TOKENS_PER_PROBLEM

    context = min(config["sequence_len"], INFERENCE_TOKENS_PER_PROBLEM)
    if any(g["prompt_tokens"] + g["output_allowance"] > context for g in workload["groups"]):
        raise ValueError("each row's prompt plus allowance must fit the model context and official token budget")
    if config["vocab_size"] <= 6:
        raise ValueError("model vocabulary cannot represent the synthetic tokens")


def _probe_eval_feasibility(model, workload):
    import torch

    from nanochat import engine

    cfg, device, dtype = model.config, model.get_device(), engine.COMPUTE_DTYPE
    groups = workload["groups"]
    # Keep the actual batch and independent maxima even though only a few columns run.
    prompts = [[0] + [6] * (g["prompt_tokens"] - 1) for g in groups for _ in range(g["rows"])]
    allowances = [g["output_allowance"] for g in groups for _ in range(g["rows"])]
    cap = workload["decode_iterations"]
    shape = [cfg.n_layer, workload["batch_size"], workload["dense_cache_sequence_len"],
             cfg.n_kv_head, cfg.n_embd // cfg.n_head]
    cache = {"planned_shape_per_k_or_v": shape,
             "planned_k_plus_v_bytes": 2 * math.prod(shape) * (torch.finfo(dtype).bits // 8),
             "observed_shape_per_k_or_v": None, "observed_k_plus_v_bytes": None}
    cuda = device.type == "cuda"
    phase_names = ("ragged_cache_allocation", "prefill", "decode")
    phases = {name: {"status": "not_observed", "elapsed_seconds": None,
                     "iterations": 0, "attempted_iterations": 0,
                     "device_free_bytes_at_start": None,
                     "peak_allocated_bytes": None, "peak_reserved_bytes": None}
              for name in phase_names}
    phase, start, failure = None, None, None
    stock_cache, original_forward = engine.KVCache, model.forward

    def finish(status):
        nonlocal phase, start
        row = phases[phase]
        row["status"] = status
        if cuda:
            torch.cuda.synchronize(device)
        row["elapsed_seconds"] = perf_counter() - start
        if cuda:
            row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        phase, start = None, None

    def begin(name):
        nonlocal phase, start
        if phase is not None:
            finish("ok")
        elif cuda:
            torch.cuda.synchronize(device)
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
            phases[name]["device_free_bytes_at_start"] = torch.cuda.mem_get_info(device)[0]
        phase, start = name, perf_counter()

    def allocate_cache(**kwargs):
        nonlocal failure
        if not kwargs.get("ragged"):
            phases["prefill"]["attempted_iterations"] += 1
            return stock_cache(**kwargs)
        actual = [kwargs[k] for k in ("num_layers", "batch_size", "seq_len", "num_heads", "head_dim")]
        if actual != shape or kwargs["dtype"] != dtype or kwargs["device"] != device:
            raise RuntimeError("fixed engine requested cache geometry different from the planned workload")
        begin("ragged_cache_allocation")
        row = phases[phase]
        row["attempted_iterations"] += 1
        try:
            kv = stock_cache(**kwargs)
        except torch.OutOfMemoryError:
            failure = "ragged_cache_allocator_oom"
            raise
        row["iterations"] += 1
        cache["observed_shape_per_k_or_v"] = list(kv.k_cache.shape)
        cache["observed_k_plus_v_bytes"] = kv.k_cache.nbytes + kv.v_cache.nbytes
        begin("prefill")
        return kv

    def observe_forward(*args, **kwargs):
        if phase == "decode":
            phases[phase]["attempted_iterations"] += 1
        row = phases[phase]
        result = original_forward(*args, **kwargs)
        row["iterations"] += 1
        return result

    def inert_sample(*args, **kwargs):
        if phase == "prefill":
            begin("decode")
        return terminal if phases["decode"]["iterations"] + 1 == cap else ordinary

    try:
        with torch.inference_mode():
            ordinary = torch.full((1, 1), 6, dtype=torch.long, device=device)
            terminal = torch.full((1, 1), 1, dtype=torch.long, device=device)
            model.eval()
            with (patch.object(engine, "KVCache", allocate_cache),
                  patch.object(engine, "sample_next_token", inert_sample),
                  patch.object(model, "forward", observe_forward)):
                _, steps = engine.Engine(model, _FeasibilityTokenizer()).generate_multi(
                    prompts, num_samples=1, max_tokens=allowances, temperature=0.0)
            finish("ok")
            expected = [min(cap, allowance) for allowance in allowances]
            if (steps != expected or phases["prefill"]["iterations"] != workload["batch_size"]
                    or phases["decode"]["iterations"] != cap or cache["observed_shape_per_k_or_v"] != shape
                    or cache["observed_k_plus_v_bytes"] != cache["planned_k_plus_v_bytes"]):
                raise RuntimeError("fixed engine observations did not match the planned workload")
    except (RuntimeError, OSError, AssertionError) as exc:
        kind = failure or ("phase_oom" if isinstance(exc, torch.OutOfMemoryError) and phase else "infrastructure")
        failure_info = {"kind": kind, "phase": phase, "message": str(exc)}
        if phase is not None:
            try:
                finish("failed")
            except RuntimeError as measurement_error:
                failure_info["measurement_error"] = str(measurement_error)
        return cache, phases, failure_info
    return cache, phases, None


def _run_eval_feasibility(args):
    import re

    import torch

    workload = _eval_workload(args.group, args.decode_iterations)
    if any(key in os.environ for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE")):
        raise ValueError("Run the single-GPU feasibility diagnostic outside a distributed job")
    limits = ["One cold synthetic engine batch; no suite, solver, scorer, programs, or greedy sampling.",
              "Inert tokens bound observed decode; times apply only to this workload and observed layout.",
              "CUDA peaks measure the PyTorch allocator, not total device usage; non-CUDA peaks are unknown.",
              "Backend identifies the stock attention dispatch (FA3 or PyTorch SDPA), not the individual SDPA kernels.",
              "Does not estimate full-suite time, grant launch/release approval, or replace public A100 acceptance."]
    timing = {"layout": None, "workload": workload, "phases": None}
    target = {"device": "NVIDIA A100-80GB", "device_type": "cuda", "world_size": 1,
              "dtype": "torch.bfloat16", "batch_size": _EVAL_BATCH_SIZE,
              "native_evaluation_time_limit_seconds": 7200, "hardware_observed": None,
              "backend": None}
    result = {"schema_version": 1, "run_id": args.run_id, "tool": "eval-feasibility",
              "scope": "prospective synthetic fixed ragged engine feasibility", "status": "not_observed",
              "source_revision": source_revision(), "target": target, "timing": timing, "limits": limits,
              "cache": None, "failure": None, "checkpoint": None, "origin": None, "model_config": None}
    if args.device == "cuda" and not torch.cuda.is_available():
        limits.append("The target A100-80GB hardware and backend remain unknown.")
        result["failure"] = {"kind": "infrastructure", "phase": "device_initialization",
                             "message": "requested CUDA device is unavailable"}
        return result
    with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}), redirect_stdout(sys.stderr):
        from .decision import _official_layout

        device = torch.device("cuda", 0) if args.device == "cuda" else torch.device("cpu")
        try:
            observed = _official_layout(args.device, 1)
            if device.type == "cuda":
                observed["device_memory_bytes"] = torch.cuda.get_device_properties(device).total_memory
                observed["device_free_bytes_before_model"] = torch.cuda.mem_get_info(device)[0]
        except (RuntimeError, OSError) as exc:
            result["failure"] = {"kind": "infrastructure", "phase": "device_initialization", "message": str(exc)}
            return result
        timing["layout"] = observed
        if (device.type == "cuda" and observed["device_memory_bytes"] >= 80_000_000_000
                and re.search(r"\bA100\b.*\b80\s*GB\b", observed["device"], re.IGNORECASE)
                and not re.search(r"\bMIG\b", observed["device"], re.IGNORECASE)):
            target["hardware_observed"] = observed["device"]
            if observed["dtype"] == target["dtype"]:
                target["backend"] = observed["backend"]
        if target["backend"] is None:
            limits.append("The target A100-80GB BF16 backend remains unknown; this is not target-layout evidence.")
        try:
            if args.checkpoint:
                result["origin"] = {"type": "official_strict_checkpoint_load", "requested": args.checkpoint}
                model, _, result["checkpoint"] = _load_runtime_checkpoint(
                    args.checkpoint, device, validate_config=lambda config: _validate_eval_context(workload, config))
            else:
                config_bytes = Path(args.config).read_bytes()
                config = json.loads(config_bytes)
                _validate_eval_context(workload, config)
                result["origin"] = {"type": "resolved_config_provisioned", "config_sha256": sha256(config_bytes).hexdigest(),
                                    "seed": args.seed}
                model = provision_model(config, device, args.seed)
        except (RuntimeError, OSError, AssertionError) as exc:
            result["failure"] = {"kind": "model_provisioning_oom" if isinstance(exc, torch.OutOfMemoryError)
                                 else "infrastructure", "phase": "model_provisioning", "message": str(exc)}
            return result
        result["model_config"] = asdict(model.config)
        result["cache"], timing["phases"], result["failure"] = _probe_eval_feasibility(model, workload)
    failure = result["failure"]
    if failure is None:
        result["status"] = "ok" if target["backend"] is not None else "partial"
    elif failure["kind"] in {"ragged_cache_allocator_oom", "phase_oom"}:
        result["status"] = "failed"
    return result


def register(subparsers):
    parser = subparsers.add_parser("runtime", help="Measure actual-graph matmuls and cache/greedy parity")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="Path to a JSON object containing the resolved GPTConfig fields")
    source.add_argument("--checkpoint", help="Explicit base|sft|rl:tag:step (fixed cache tokenizer)")
    parser.add_argument("--tokenizer-dir", help="Matching tokenizer for a provisioned graph")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--length", type=int, help=f"Probe positions, 4..{_MAX_PROBE_LENGTH} (default: min(16, model context))")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.set_defaults(handler=_run)

    fa3 = subparsers.add_parser("fa3-window", help="Qualify C10's real short window on stock BF16 CUDA FA3")
    fa3.add_argument("--config", type=Path, required=True, help="JSON object containing the plan's resolved C10 model_config")
    fa3.add_argument("--world-size", type=int, default=1, help="Intended homogeneous launch world size (probe runs on one GPU)")
    fa3.add_argument("--microbatch", type=int, help="Training sequences per probed rank (default: stock 1, mini 2)")
    fa3.set_defaults(handler=_run_fa3_window)

    feasibility = subparsers.add_parser("eval-feasibility", help="Try the fixed 256-row ragged evaluator cache on inert tokens")
    source = feasibility.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="JSON object with the exact resolved GPTConfig")
    source.add_argument("--checkpoint", help="Explicit base|sft|rl:tag:step (strict load)")
    feasibility.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    feasibility.add_argument("--group", action="append", type=int, nargs=3, required=True,
                             metavar=("ROWS", "PROMPT_TOKENS", "OUTPUT_ALLOWANCE"),
                             help="Synthetic row group with post-metering allowance; repeat to total 256 rows")
    feasibility.add_argument("--decode-iterations", type=int, default=2,
                             help=f"Observed decode columns, at most {_MAX_FEASIBILITY_DECODE_ITERATIONS} (default: 2)")
    feasibility.add_argument("--seed", type=int, default=42, help="Seed for a provisioned graph")
    feasibility.set_defaults(handler=_run_eval_feasibility)


def _independent_window_attention(q, k, v, *, causal, window_size):
    """Reference for equal-length uncached MHA with explicit absolute-position masks."""
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if not causal or q.shape != k.shape or k.shape != v.shape or window_size[1] != 0:
        raise ValueError("FA3 window reference requires causal, equal-length MHA with zero right window")
    left, _ = window_size
    positions = torch.arange(q.shape[1], device=q.device)
    distance = positions[:, None] - positions[None, :]
    allowed = distance >= 0
    if left >= 0:
        allowed &= distance <= left
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=allowed,
        ).transpose(1, 2)


def _window_cache_checks(model, ids, *, left, atol, rtol):
    import torch

    from nanochat.common import COMPUTE_DTYPE
    from nanochat.engine import KVCache
    from nanochat.flash_attention import flash_attn

    cfg = model.config
    starts = (left, left + 2)
    if ids.shape != (2, left + 4):
        raise ValueError("Two equal-length sequences must cover both sides of the local window edge")

    def make_cache(rows, ragged=False):
        return KVCache(batch_size=rows, num_heads=cfg.n_kv_head, seq_len=ids.shape[1],
                       head_dim=cfg.n_embd // cfg.n_head, num_layers=cfg.n_layer,
                       device=ids.device, dtype=COMPUTE_DTYPE, ragged=ragged)

    def close(actual, expected):
        return _rows_close(actual, expected, atol, rtol)

    with torch.inference_mode():
        # By causality, the uncached forward gives the reference logits for
        # every prefix without exercising either cache or fallback logic.
        with patch.object(flash_attn, "flash_attn_func", _independent_window_attention):
            reference = model(ids)
        selected = slice(left - 1, None)
        prefill = close(model(ids)[:, selected], reference[:, selected])
        ordinary_checks, ragged_checks = [], []
        ragged = make_cache(2, ragged=True)
        for row, start in enumerate(starts):
            cache = make_cache(1)
            seq, ref = ids[row:row+1], reference[row:row+1]
            cached = model(seq[:, :start], kv_cache=cache)
            ordinary_checks.append(close(cached[:, -1:], ref[:, start-1:start]))
            if cache.get_pos() != start:
                raise ValueError("Incorrect ordinary FA3 prefill cache position")
            ragged.prefill_rows(cache, row, row + 1)
            for pos in (start, start + 1):
                logits = model(seq[:, pos:pos+1], kv_cache=cache)
                if cache.get_pos() != pos + 1:
                    raise ValueError("Incorrect ordinary FA3 decode cache position")
                ordinary_checks.append(close(logits, ref[:, pos:pos+1]))

        if ragged.cache_seqlens.tolist() != list(starts):
            raise ValueError("Incorrect FA3 ragged prefill positions")
        for offset in range(2):
            pos = [start + offset for start in starts]
            step = model(torch.stack([ids[row, p:p+1] for row, p in enumerate(pos)]), kv_cache=ragged)
            if ragged.cache_seqlens.tolist() != [p + 1 for p in pos]:
                raise ValueError("Incorrect FA3 ragged decode positions")
            for row, p in enumerate(pos):
                ragged_checks.append(close(step[row:row+1], reference[row:row+1, p:p+1]))
    return {"prefill": [prefill], "ordinary_decode": ordinary_checks, "ragged_decode": ragged_checks}


def _c10_fa3_config(config):
    from nanochat.gpt import build_model_config

    width = config.get("n_embd") if isinstance(config, dict) else None
    if type(width) is int and width in (192, 384, 768):
        cfg = build_model_config(depth=12, aspect_ratio=width // 12, head_dim=width // 6, max_seq_len=1024,
                                 n_kv_head=6, window_pattern="SSSL")
        exact = asdict(cfg)
        if config == exact and all(type(config[key]) is type(value) for key, value in exact.items()):
            return cfg
    raise ValueError("FA3 qualification requires the exact resolved d12×192, d12×384 or d12×768 C10 SSSL config")


def _run_fa3_window(args):
    import torch

    if args.world_size < 1:
        raise ValueError("--world-size must be positive")
    train_batch = getattr(args, "microbatch", None)
    if train_batch is not None and (type(train_batch) is not int or train_batch < 1):
        raise ValueError("--microbatch must be a positive integer")
    if any(key in os.environ for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE")):
        raise ValueError("Run FA3 qualification outside an existing distributed job")
    if not torch.cuda.is_available():
        raise ValueError("FA3 qualification requires BF16 CUDA and stock FA3; SDPA is not a qualification fallback")
    # In a fresh CLI process, restrict the stock loader to installed or
    # cached FA3 kernels so the probe runs offline.
    with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}), redirect_stdout(sys.stderr):
        from nanochat.common import COMPUTE_DTYPE
        from nanochat.flash_attention import HAS_FA3, USE_FA3

        from .decision import _official_layout

        if not HAS_FA3 or not USE_FA3 or COMPUTE_DTYPE != torch.bfloat16:
            raise ValueError("FA3 qualification requires stock BF16 CUDA FA3 from a local kernel; SDPA is not a qualification fallback")
        config = json.loads(args.config.read_text(encoding="utf-8"))
        cfg = _c10_fa3_config(config)
        layout = _official_layout("cuda", args.world_size)
        revision = source_revision()
        if revision is None:
            raise ValueError("Cannot bind FA3 qualification to the source revision")
        _source_gate(_REPO_ROOT, revision)
        kernel_sha256 = fa3_kernel_identity()
        device = torch.device("cuda", 0)
        model = provision_model(config, device, seed=42)
    left = 256
    if model.window_sizes != [(left, 0), (left, 0), (left, 0), (1024, 0)] * 3:
        raise ValueError("Unexpected C10 local/global window pattern")
    rng = torch.Generator(device=device).manual_seed(42)
    if train_batch is None:
        train_batch = 1 if cfg.n_embd == 768 else 2
    tokens = torch.randint(cfg.vocab_size, (train_batch, cfg.sequence_len + 1), generator=rng, device=device)
    model.train()
    loss = model(tokens[:, :-1], tokens[:, 1:])
    params = tuple(model.parameters())
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    absent = sum(g is None for g in grads)
    finite = torch.stack([loss.detach().isfinite(), *(g.isfinite().all() for g in grads if g is not None)]).tolist()
    loss_value = loss.detach().item() if finite[0] else None
    del grads, loss
    model.eval()
    ids = torch.randint(cfg.vocab_size, (2, left + 4), generator=rng, device=device)
    atol, rtol = 0.003, 0.02
    # Large values just outside the window expose a one-key mask error
    # that the randomly initialized model's logits might hide.
    with torch.inference_mode():
        q = torch.zeros((1, left + 3, cfg.n_head, cfg.n_embd // cfg.n_head),
                        dtype=COMPUTE_DTYPE, device=device)
        v = q.clone()
        v[:, 0], v[:, 1], v[:, 2] = 256, 128, 64
        mask_args = {"causal": True, "window_size": (left, 0)}
        from nanochat.flash_attention import flash_attn
        edge = _rows_close(flash_attn.flash_attn_func(q, q, v, **mask_args)[:, left:],
                           _independent_window_attention(q, q, v, **mask_args)[:, left:], atol, rtol)
    details = _window_cache_checks(model, ids, left=left, atol=atol, rtol=rtol)
    checks = {"training": absent == 0 and all(finite),
              **{phase: all(row["ok"] for row in rows) for phase, rows in details.items()}}
    checks["prefill"] &= edge["ok"]
    return {"schema_version": 1, "run_id": args.run_id, "tool": "fa3-window",
            "scope": "native_fa3_c10_synthetic_window_launch_qualification",
            "status": "ok" if all(checks.values()) else "failed",
            "source_revision": revision, "config": config, "layout": layout, "checks": checks,
            "fa3_kernel_sha256": kernel_sha256,
            "observations": {"train_loss": loss_value, "missing_gradients": absent,
                             "finite_gradients": all(finite[1:]), "training_positions": cfg.sequence_len,
                             "training_batch_size": train_batch, "ragged_batch_size": 2, "distributed_execution": False,
                             "fields_compared": "Representative logits around the local edge and a sentinel attention edge",
                             "native_attention_edge": edge,
                             "reference": "uncached math SDPA with an independent explicit causal local mask",
                             "logit_atol": atol, "logit_rtol": rtol, "logits": details}}
