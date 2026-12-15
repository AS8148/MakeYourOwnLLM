"""Observe attention routing, projection RMS, and logit softcap slopes on frozen token IDs."""

from __future__ import annotations

import math
import os
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

from ._common import (
    _cpu_offline_imports,
    decode_json,
    load_checkpoint_model,
    make_receipt,
    require,
    sha256_bytes,
    sha256_file,
    source_revision,
)


def _validate_positions(values: object, length: int, name: str) -> None:
    if (
        not isinstance(values, list)
        or not 1 <= len(values) <= length
        or any(type(pos) is not int or not 0 <= pos < length for pos in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(f"{name} must contain distinct zero-based positions in the frozen sequence")


def _validate_examples(examples: object, config: Any) -> None:
    require(isinstance(examples, list) and bool(examples), "supply a nonempty list of frozen token examples")
    require(config.vocab_size >= 2, "top-two margins require at least two vocabulary entries")
    seen: set[str] = set()
    for example in examples:
        require(
            isinstance(example, dict) and set(example) == {"id", "tokens", "queries"},
            "each frozen example needs exactly id, tokens, and queries",
        )
        ident, ids, queries = example["id"], example["tokens"], example["queries"]
        require(isinstance(ident, str) and bool(ident.strip()) and ident not in seen, "example IDs must be distinct")
        seen.add(ident)
        require(
            isinstance(ids, list)
            and 2 <= len(ids) <= config.sequence_len
            and all(type(tok) is int and 0 <= tok < config.vocab_size for tok in ids),
            "invalid token IDs for model sequence_len / vocab_size",
        )
        require(isinstance(queries, list) and bool(queries), "queries must be a nonempty list")
        for query in queries:
            require(
                isinstance(query, dict)
                and {"position", "relevant_keys"} <= set(query)
                and set(query) <= {"position", "relevant_keys", "target_token_id"},
                "queries need position and relevant_keys, with optional target_token_id",
            )
            _validate_positions(query["relevant_keys"], len(ids), "relevant_keys")
            if "target_token_id" in query:
                target = query["target_token_id"]
                require(type(target) is int and 0 <= target < config.vocab_size, "target_token_id out of range")
        _validate_positions([query["position"] for query in queries], len(ids), "queries")


def _key_spans(positions: list[tuple[int, int]], left: int) -> Any:
    """Group overlapping or contiguous valid key ranges (exclusive stop)."""
    start = stop = 0
    rows: list[tuple[int, int, int]] = []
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


def _attention_metrics(q: Any, keys: Any, relevant_offsets: list[int]) -> dict[str, Any]:
    import torch

    heads, width = q.shape
    kv_heads, _, valid_keys = keys.shape
    query = q.to(keys.dtype).reshape(kv_heads, heads // kv_heads, width)
    scores = torch.bmm(query, keys).mul_(width**-0.5).reshape(heads, -1)
    probs = scores.softmax(dim=-1)
    lags = torch.arange(valid_keys - 1, -1, -1, device=q.device, dtype=keys.dtype)
    mass = probs[:, relevant_offsets].sum(dim=-1) if relevant_offsets else probs.new_zeros(heads)
    peak = probs.amax(dim=-1).masked_fill_(~scores.amin(dim=-1).isfinite(), torch.nan)
    return {
        "relevant_key_mass_by_head": mass,
        "peak_key_mass_by_head": peak,
        "mean_attended_lag_by_head": probs.mv(lags),
        "query_rms_by_head": query.norm(dim=-1).reshape(heads).mul_(width**-0.5),
        "current_key_rms_by_kv_head": keys[:, :, -1].norm(dim=-1).mul_(width**-0.5),
    }


def _top_metrics(values: Any) -> dict[str, Any]:
    maximum, winner = values.max(dim=-1)
    runner_up = values.topk(2, dim=-1).values[:, 1]
    return {
        "top_token_id": winner,
        "top_margin": maximum.double() - runner_up,
        "top_tie_count": (values == maximum[:, None]).sum(dim=-1),
        "max_abs_logit": values.abs().amax(dim=-1),
    }


class _Observation:
    """Collect attention, output-projection RMS, and logit-softcap metrics for one example."""

    def __init__(self, example: dict[str, Any], block_sources: tuple[int, ...], softcap: float | None, device: Any):
        import torch

        self.queries = example["queries"]
        positions = [query["position"] for query in self.queries]
        self.positions = torch.tensor(positions, device=device)
        self.sorted_positions = sorted(enumerate(positions), key=lambda pair: pair[1])
        self.block_sources = block_sources
        self.softcap = softcap
        self.slot: int | None = None
        self.values: list[tuple[dict[str, Any], str, Any]] = []
        self.report: dict[str, Any] = {
            "id": example["id"],
            "token_count": len(example["tokens"]),
            "attention": [],
            "projection_features": [],
            "logits": [],
        }

    def record(self, row: dict[str, Any], **metrics: Any) -> dict[str, Any]:
        self.values.extend((row, key, tensor) for key, tensor in metrics.items())
        return row

    def attention(self, slot: int, q: Any, k: Any, window_size: tuple[int, int]) -> None:
        require(slot == len(self.report["attention"]) and window_size[1] == 0, "requires ordered causal attention")
        self.slot = slot
        rows: list[Any] = [None] * len(self.queries)
        for start, stop, group in _key_spans(self.sorted_positions, window_size[0]):
            keys = k[0, start:stop].double().permute(1, 2, 0)
            for index, first, pos in group:
                offsets = [key - first for key in self.queries[index]["relevant_keys"] if first <= key <= pos]
                count = pos - first + 1
                rows[index] = self.record(
                    {
                        "position": pos,
                        "first_valid_key_position": first,
                        "valid_key_count": count,
                        "eligible_relevant_key_count": len(offsets),
                        "uniform_relevant_key_mass": len(offsets) / count,
                    },
                    **_attention_metrics(q[0, pos], keys[:, :, first - start : pos - start + 1], offsets),
                )
        self.report["attention"].append({"slot": slot, "window_size": list(window_size), "queries": rows})

    def projection_hook(self, owner: int, branch: str, name: str) -> Any:
        import torch

        def rms(tensor: Any) -> Any:
            selected = tensor[0].index_select(0, self.positions)
            return torch.linalg.vector_norm(selected, dim=-1, dtype=torch.float64).mul_(selected.size(-1) ** -0.5)

        def observe(_module: Any, args: tuple[Any, ...], output: Any) -> None:
            require(self.slot is not None and self.block_sources[self.slot] == owner, "projection outside expected slot")
            self.report["projection_features"].append(
                self.record(
                    {"slot": self.slot, "matrix_owner": owner, "branch": branch, "projection": name},
                    input_rms=rms(args[0]),
                    output_rms=rms(output),
                )
            )

        return observe

    def logits(self, raw: Any, effective: Any) -> None:
        require(not self.report["logits"], "defaults probe observed more than one readout per example")
        before = raw[0].index_select(0, self.positions).float()
        after = before if effective is raw else effective[0].index_select(0, self.positions).float()
        top_before = _top_metrics(before)
        top_after = top_before if after is before else _top_metrics(after)
        if self.softcap is None:
            mean_d = min_d = top_d = before.new_ones(len(self.queries))
            compressed = before.new_zeros(len(self.queries))
            derivative = None
        else:
            derivative = before.div(self.softcap).tanh_().square_().neg_().add_(1.0)
            mean_d = derivative.mean(dim=-1)
            min_d = derivative.amin(dim=-1)
            top_d = derivative.gather(1, top_before["top_token_id"][:, None]).squeeze(1)
            compressed = (derivative <= 0.5).float().mean(dim=-1)
        for idx, query in enumerate(self.queries):
            row = self.record(
                {
                    "position": query["position"],
                    "raw": self.record({}, **{k: v[idx] for k, v in top_before.items()}),
                    "effective": self.record({}, **{k: v[idx] for k, v in top_after.items()}),
                },
                cap_derivative_mean=mean_d[idx],
                cap_derivative_min=min_d[idx],
                cap_derivative_at_raw_top=top_d[idx],
                fraction_cap_derivative_le_half=compressed[idx],
            )
            if "target_token_id" in query:
                target = query["target_token_id"]
                slope = top_d[idx] if derivative is None else derivative[idx, target].clone()
                row["target"] = self.record(
                    {"token_id": target},
                    raw_logit=before[idx, target].clone(),
                    effective_logit=after[idx, target].clone(),
                    cap_derivative=slope,
                )
            self.report["logits"].append(row)

    def finish(self) -> dict[str, Any]:
        import torch

        tensors = [tensor.reshape(-1) for _, _, tensor in self.values]
        packed = tensors[0].new_empty(sum(t.numel() for t in tensors), dtype=torch.float64)
        flat = torch.cat(tensors, out=packed).tolist()
        if not all(map(math.isfinite, flat)):
            return {
                "id": self.report["id"],
                "token_count": self.report["token_count"],
                "status": "failed",
                "reason": "non-finite attention, projection, or logit metrics",
            }
        cursor = 0
        for row, key, tensor in self.values:
            stop = cursor + tensor.numel()
            if tensor.ndim:
                row[key] = flat[cursor:stop]
            else:
                row[key] = flat[cursor] if tensor.is_floating_point() else int(flat[cursor])
            cursor = stop
        for row in self.report["logits"]:
            raw_top, eff_top = row["raw"], row["effective"]
            row["top_token_changed"] = raw_top["top_token_id"] != eff_top["top_token_id"]
            row["top_margin_retained_fraction"] = (
                eff_top["top_margin"] / raw_top["top_margin"] if raw_top["top_margin"] > 0 else None
            )
        self.report["queries"] = [
            {
                "position": query["position"],
                "relevant_keys": [
                    {"position": key, "token_lag": query["position"] - key} for key in query["relevant_keys"]
                ],
            }
            for query in self.queries
        ]
        return {"status": "ok", **self.report}


def _probe_example(model: Any, example: dict[str, Any], device: Any) -> dict[str, Any]:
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
    require(
        len(observation.report["attention"]) == len(owners)
        and bool(observation.report["logits"])
        and [(row["slot"], row["branch"]) for row in features]
        == [(slot, branch) for slot in range(len(owners)) for branch in ("attn", "mlp")],
        "checkpoint observation did not cover all executed slots and named projections",
    )
    return observation.finish()


def _run(args: Any) -> dict[str, Any]:
    """Run the `defaults-probe` diagnostic subcommand."""
    import torch

    payload = args.examples.read_bytes()
    examples = decode_json(payload)
    device = torch.device(args.device)
    with ExitStack() as stack:
        if device.type == "cpu":
            stack.enter_context(_cpu_offline_imports())
        else:
            stack.enter_context(patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}))
        model, meta = load_checkpoint_model(args.checkpoint, args.metadata, device)
        _validate_examples(examples, model.config)
        results = [_probe_example(model, example, device) for example in examples]

    status = "ok" if all(row["status"] == "ok" for row in results) else "failed"
    return make_receipt(
        "defaults-probe",
        args.run_id,
        status=status,
        scope="measured_checkpoint_defaults_probe",
        source_revision=source_revision(),
        checkpoint=str(args.checkpoint),
        metadata_sha256=sha256_file(args.metadata),
        model_step=meta.get("step"),
        model=asdict(model.config),
        examples_source={"path": str(args.examples), "sha256": sha256_bytes(payload)},
        examples=results,
    )


def register(subparsers: Any) -> None:
    """Register the `defaults-probe` subcommand."""
    probe = subparsers.add_parser("defaults-probe", help="observe attention, projection RMS, and softcap slopes")
    probe.add_argument("--checkpoint", type=Path, required=True)
    probe.add_argument("--metadata", type=Path, required=True)
    probe.add_argument("--examples", type=Path, required=True)
    probe.add_argument("--device", default="cpu")
    probe.set_defaults(handler=_run)
