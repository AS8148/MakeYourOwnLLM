"""Observe inherited model defaults on a pinned checkpoint and frozen token IDs."""

from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
import math
import os
from pathlib import Path
import platform
import re
import sys
from unittest.mock import patch

from .decision import _decode
from .probes import _token_ids
from .runtime import _load_pinned_diagnostic_checkpoint, _stable_file, source_revision
from .strata import _cpu_offline_imports


def _positions(values, count, name):
    if (not isinstance(values, list) or not 1 <= len(values) <= count
            or any(type(p) is not int or not 0 <= p < count for p in values)
            or len(set(values)) != len(values)):
        raise ValueError(f"{name} must contain distinct zero-based positions in the frozen sequence")


def _validate_examples(examples, config):
    if not isinstance(examples, list) or not examples:
        raise ValueError("Supply a nonempty list of frozen development token examples")
    if config.vocab_size < 2:
        raise ValueError("Top-two margins require at least two vocabulary entries")
    seen = set()
    for example in examples:
        if not isinstance(example, dict) or set(example) != {"id", "tokens", "queries"}:
            raise ValueError("Each frozen example needs exactly id, tokens and queries")
        ident, ids, queries = (example[k] for k in ("id", "tokens", "queries"))
        if not isinstance(ident, str) or not ident.strip() or ident in seen:
            raise ValueError("Frozen examples need distinct non-blank IDs")
        seen.add(ident)
        _token_ids(ids, min_length=2, max_length=config.sequence_len)
        if max(ids) >= config.vocab_size:
            raise ValueError("Token ID outside loaded graph vocabulary")
        if not isinstance(queries, list) or any(not isinstance(q, dict)
                or q.keys() - {"position", "relevant_keys", "target_token_id"}
                or not {"position", "relevant_keys"} <= q.keys() for q in queries):
            raise ValueError("Queries need position and relevant_keys, with an optional target_token_id")
        _positions([q["position"] for q in queries], len(ids), "queries")
        for query in queries:
            _positions(query["relevant_keys"], len(ids), "relevant_keys")
            if "target_token_id" in query:
                target = query["target_token_id"]
                if type(target) is not int or not 0 <= target < config.vocab_size:
                    raise ValueError("target_token_id outside loaded graph vocabulary")


def _key_spans(positions, left):
    """Group overlapping or contiguous valid key ranges (exclusive stop)."""
    start = stop = 0
    rows = []
    for index, position in positions:
        first = 0 if left < 0 else max(0, position - left)
        if rows and first > stop:
            yield start, stop, rows
            rows = []
        if not rows:
            start = first
        stop = position + 1
        rows.append((index, first, position))
    yield start, stop, rows


def _attention_metrics(q, keys, relevant_offsets):
    import torch

    # Group consecutive query heads by their KV head. No KV head repetition,
    # and scores are [query_heads, valid_keys] for just this one query.
    heads, width = q.shape
    kv_heads, _, valid_keys = keys.shape
    query = q.to(keys.dtype).reshape(kv_heads, heads // kv_heads, width)
    scores = torch.bmm(query, keys).mul_(width ** -0.5).reshape(heads, -1)
    probs = scores.softmax(dim=-1)
    lags = torch.arange(valid_keys - 1, -1, -1, device=q.device, dtype=keys.dtype)
    mass = probs[:, relevant_offsets].sum(dim=-1) if relevant_offsets else probs.new_zeros(heads)
    # Softmax can hide a non-finite key by assigning a -inf score zero mass.
    peak = probs.amax(dim=-1).masked_fill_(~scores.amin(dim=-1).isfinite(), torch.nan)
    return {"relevant_key_mass_by_head": mass, "peak_key_mass_by_head": peak,
            "mean_attended_lag_by_head": probs.mv(lags),
            "query_rms_by_head": query.norm(dim=-1).reshape(heads).mul_(width ** -0.5),
            "current_key_rms_by_kv_head": keys[:, :, -1].norm(dim=-1).mul_(width ** -0.5)}


def _top_metrics(values):
    maximum, winner = values.max(dim=-1)
    runner_up = values.topk(2, dim=-1).values[:, 1]
    return {"top_token_id": winner, "top_margin": maximum.double() - runner_up,
            "top_tie_count": (values == maximum[:, None]).sum(dim=-1),
            "max_abs_logit": values.abs().amax(dim=-1)}


class _Observation:
    def __init__(self, example, block_sources, softcap, device):
        import torch

        self.queries = example["queries"]
        positions = [q["position"] for q in self.queries]
        self.positions = torch.tensor(positions, device=device)
        self.sorted_positions = sorted(enumerate(positions), key=lambda pair: pair[1])
        self.block_sources = block_sources
        self.softcap = softcap
        self.slot = None
        self.values = []
        self.report = {"id": example["id"], "token_count": len(example["tokens"]), "attention": [],
                       "projection_features": [], "logits": []}

    def record(self, row, **metrics):
        self.values.extend((row, key, tensor) for key, tensor in metrics.items())
        return row

    def attention(self, slot, q, k, window_size):
        if slot != len(self.report["attention"]) or window_size[1] != 0:
            raise ValueError("Defaults probe requires ordered logical slots with causal attention windows")
        self.slot = slot
        rows = [None] * len(self.queries)
        for start, stop, group in _key_spans(self.sorted_positions, window_size[0]):
            # Widen before dot products and RMS; finite kernel inputs can overflow FP32 reductions.
            keys = k[0, start:stop].double().permute(1, 2, 0)
            for index, first, pos in group:
                offsets = [key - first for key in self.queries[index]["relevant_keys"] if first <= key <= pos]
                count = pos - first + 1
                rows[index] = self.record(
                    {"position": pos, "first_valid_key_position": first, "valid_key_count": count,
                     "eligible_relevant_key_count": len(offsets), "uniform_relevant_key_mass": len(offsets) / count},
                    **_attention_metrics(q[0, pos], keys[:, :, first - start:pos - start + 1], offsets))
        self.report["attention"].append({"slot": slot, "window_size": list(window_size), "queries": rows})

    def projection_hook(self, owner, branch, name):
        import torch

        def rms(tensor):
            selected = tensor[0].index_select(0, self.positions)
            return torch.linalg.vector_norm(selected, dim=-1, dtype=torch.float64).mul_(selected.size(-1) ** -0.5)

        def observe(_module, args, output):
            if self.slot is None or self.block_sources[self.slot] != owner:
                raise ValueError("Observed an output projection outside its expected logical slot")
            self.report["projection_features"].append(self.record(
                {"slot": self.slot, "matrix_owner": owner, "branch": branch, "projection": name},
                input_rms=rms(args[0]), output_rms=rms(output)))
        return observe

    def logits(self, raw, effective):
        if self.report["logits"]:
            raise ValueError("Defaults probe observed more than one readout per example")
        before = raw[0].index_select(0, self.positions).float()
        after = before if effective is raw else effective[0].index_select(0, self.positions).float()
        top_before = _top_metrics(before)
        top_after = top_before if after is before else _top_metrics(after)
        if self.softcap is None:
            mean_derivative = min_derivative = top_derivative = before.new_ones(len(self.queries))
            compressed = before.new_zeros(len(self.queries))
            derivative = None
        else:
            # Analytic derivative on the observed raw FP32 values, not a gradient measurement.
            derivative = before.div(self.softcap).tanh_().square_().neg_().add_(1.0)
            mean_derivative = derivative.mean(dim=-1)
            min_derivative = derivative.amin(dim=-1)
            top_derivative = derivative.gather(1, top_before["top_token_id"][:, None]).squeeze(1)
            compressed = (derivative <= 0.5).float().mean(dim=-1)
        for i, query in enumerate(self.queries):
            position = query["position"]
            row = self.record({"position": position,
                               "raw": self.record({}, **{k: v[i] for k, v in top_before.items()}),
                               "effective": self.record({}, **{k: v[i] for k, v in top_after.items()})},
                              cap_derivative_mean=mean_derivative[i], cap_derivative_min=min_derivative[i],
                              cap_derivative_at_raw_top=top_derivative[i], fraction_cap_derivative_le_half=compressed[i])
            if "target_token_id" in query:
                target = query["target_token_id"]
                slope = top_derivative[i] if derivative is None else derivative[i, target].clone()
                row["target"] = self.record({"token_id": target}, raw_logit=before[i, target].clone(),
                                            effective_logit=after[i, target].clone(), cap_derivative=slope)
            self.report["logits"].append(row)

    def finish(self):
        import torch

        # One compact host transfer per example; no activations, attention rows
        # or vocabulary logits are retained by the receipt builder.
        tensors = [tensor.reshape(-1) for _, _, tensor in self.values]
        packed = tensors[0].new_empty(sum(t.numel() for t in tensors), dtype=torch.float64)
        flat = torch.cat(tensors, out=packed).tolist()
        if not all(map(math.isfinite, flat)):
            return {"id": self.report["id"], "token_count": self.report["token_count"], "status": "failed",
                    "reason": "Non-finite selected attention, pre-projection feature or logit metrics"}
        start = 0
        for row, key, tensor in self.values:
            stop = start + tensor.numel()
            if tensor.ndim:
                row[key] = flat[start:stop]
            else:
                row[key] = flat[start] if tensor.is_floating_point() else int(flat[start])
            start = stop
        for row in self.report["logits"]:
            a, b = row["raw"], row["effective"]
            row["top_token_changed"] = a["top_token_id"] != b["top_token_id"]
            row["top_margin_retained_fraction"] = b["top_margin"] / a["top_margin"] if a["top_margin"] > 0 else None
        self.report["queries"] = [
            {"position": q["position"], "relevant_keys": [
                {"position": key, "token_lag": q["position"] - key} for key in q["relevant_keys"]]}
            for q in self.queries]
        return {"status": "ok", **self.report}


def _probe_example(model, example, device):
    import torch

    owners = model.block_sources
    with torch.inference_mode(), ExitStack() as stack:
        observation = _Observation(example, owners, model.config.logit_softcap, device)
        for owner in sorted(set(owners)):
            for branch in ("attn", "mlp"):
                name = f"transformer.h.{owner}.{branch}.c_proj"
                handle = model.get_submodule(name).register_forward_hook(observation.projection_hook(owner, branch, name))
                stack.callback(handle.remove)
        ids = torch.tensor([example["tokens"]], device=device)
        model._forward_logits(ids, None, defaults_observer=observation)
    features = observation.report["projection_features"]
    if (len(observation.report["attention"]) != len(owners) or not observation.report["logits"]
            or [(row["slot"], row["branch"]) for row in features]
            != [(slot, branch) for slot in range(len(owners)) for branch in ("attn", "mlp")]):
        raise ValueError("Checkpoint observation did not cover all executed slots and named projection calls")
    return observation.finish()


def _run(args):
    import torch

    with _stable_file(args.examples) as stream:
        payload = stream.read()
    examples = _decode(payload)
    source = {"path": str(args.examples), "sha256": sha256(payload).hexdigest()}
    del payload
    device = torch.device(args.device)
    pins = {"model_sha256": args.expect_checkpoint_sha256, "meta_sha256": args.expect_metadata_sha256,
            "tokenizer_sha256": args.expect_tokenizer_sha256}
    with ExitStack() as stack:
        if device.type == "cpu":
            # FA3 discovery runs at import time; hide CUDA even if torch initialized it earlier.
            stack.enter_context(_cpu_offline_imports())
        else:
            stack.enter_context(patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}))
            # The kernel resolver reads the Hub's import-time constant, not the
            # environment, if the dependency was already imported by the caller.
            if hub_constants := sys.modules.get("huggingface_hub.constants"):
                stack.enter_context(patch.object(hub_constants, "HF_HUB_OFFLINE", True))
        from nanochat import flash_attention
        from nanochat.common import COMPUTE_DTYPE

        if device.type == "cpu":
            stack.enter_context(patch.object(flash_attention, "USE_FA3", False))
            hardware = {"architecture": platform.machine(), "processor": platform.processor() or None}
        else:
            hardware = {"device_name": torch.cuda.get_device_name(device),
                        "compute_capability": list(torch.cuda.get_device_capability(device))}
        model, checkpoint = _load_pinned_diagnostic_checkpoint(args.checkpoint, device, expected_digests=pins)
        _validate_examples(examples, model.config)
        backend = "FA3" if flash_attention.USE_FA3 else "automatic SDPA"
        results = [_probe_example(model, example, device) for example in examples]
    return {"schema_version": 1, "tool": "defaults-probe", "run_id": args.run_id,
            "scope": "pinned_model_snapshot_on_supplied_frozen_development_tokens",
            "status": "ok" if all(row["status"] == "ok" for row in results) else "failed",
            "source_revision": source_revision(), "checkpoint": checkpoint, "model_config": asdict(model.config),
            "rotary_buffers_present": {"cos": model.cos is not None, "sin": model.sin is not None},
            "device": str(device), "forward_attention_backend": backend, "example_source": source, "examples": results,
            "runtime": {"compute_dtype": str(COMPUTE_DTYPE), "torch_version": str(torch.__version__),
                        "hardware": hardware},
            "notes": [
                "Inputs and relevance annotations are caller-supplied development token positions, not scorer outputs.",
                "Lag is query position minus key position. Only causal, in-window keys count in the attention denominator.",
                "Per-head mass is a selected-row math reconstruction from the kernel's Q/K inputs, not a native-kernel equality, attribution, or quality claim.",
                "Q/K RMS describes the actual kernel inputs at the query position, after enabled graph transforms and gain.",
                "Projection input and branch output RMS are over channels at the listed query positions, in query order, per logical call.",
                "Readout metrics use actual cropped FP32 logits; top-token IDs use first maximum and ties use exact FP32 equality.",
                "Cap slopes use the analytic derivative evaluated in FP32 (identity gives one); the half-slope fraction covers the valid vocabulary.",
                "No generation, optimizer, training corpus, or official evaluator is used.",
            ]}


def _sha256(value):
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("expected a lowercase SHA-256 digest")
    return value


def register(subparsers):
    parser = subparsers.add_parser("defaults-probe", help="Measure default mechanisms on a pinned checkpoint and frozen token IDs")
    parser.add_argument("--checkpoint", required=True, help="Explicit STAGE:TAG:STEP (fixed cache tokenizer)")
    for artifact in ("checkpoint", "metadata", "tokenizer"):
        parser.add_argument(f"--expect-{artifact}-sha256", required=True, type=_sha256)
    parser.add_argument("--examples", type=Path, required=True, help=(
        "Frozen development JSON list with id, tokens, and queries (zero-based position, relevant_keys, optional target_token_id)"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.set_defaults(handler=_run)
