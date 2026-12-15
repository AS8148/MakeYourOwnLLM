"""Opt-in PT/SFT step telemetry recorder and training log analyzer."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

from ._common import make_receipt

_STEP_LOG_RE = re.compile(r"step\s+(\d+)(?:/\d+)?\s*\|\s*loss:\s*([0-9eE.+\-naninf]+)")


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    """Register opt-in `--telemetry*` CLI arguments on a training script parser."""
    parser.add_argument("--telemetry", help="Write bounded rank-zero step JSONL; must not already exist")
    parser.add_argument("--telemetry-start", type=int, default=0, help="First sampled zero-based loop index")
    parser.add_argument("--telemetry-steps", type=int, default=20, help="Consecutive attempts to sample (1-200)")
    parser.add_argument(
        "--telemetry-update-elements",
        type=int,
        default=0,
        help="Probe this many prefix elements of the first optimizer tensor per group on rank zero (0-4096)",
    )
    parser.add_argument(
        "--telemetry-gradient-names",
        default=argparse.SUPPRESS,
        help="Record rank-zero accumulated gradients for exact comma-separated parameter names (requires --telemetry)",
    )


def _resolve_gradient_parameters(model: Any, selector: str) -> list[tuple[Any, dict[str, Any]]]:
    names = selector.split(",")
    if any(not name or any(ch.isspace() for ch in name) for name in names) or len(set(names)) != len(names):
        raise ValueError("--telemetry-gradient-names requires unique, nonempty exact names separated by commas")
    parameters = dict(model.named_parameters())
    unknown = [name for name in names if name not in parameters]
    if unknown:
        raise ValueError(f"--telemetry-gradient-names has unknown model parameters: {', '.join(unknown)}")

    block_sources = getattr(model, "block_sources", ())
    selected = []
    for name in names:
        param = parameters[name]
        owner, visits = None, None
        slot = re.fullmatch(r"transformer\.h\.(\d+)\.(.+)", name)
        if block_sources and slot:
            owner, suffix = int(slot[1]), slot[2]
            visits = (
                [idx for idx, src in enumerate(block_sources) if src == owner]
                if suffix.startswith(("attn.c_", "mlp."))
                else [owner]
            )
        selected.append((
            param,
            {
                "name": name,
                "elements": param.numel(),
                "shape": tuple(param.shape),
                "physical_owner_layer": owner,
                "logical_layers": visits,
            },
        ))
    return selected


def open_training_telemetry(
    args: Any,
    *,
    stage: str,
    start_index: int,
    optimizer: Any,
    model: Any,
    device: Any,
    rank: int,
    world_size: int,
    dtype: Any,
    checkpoint_tag: str,
    loss_contract: str,
    resumed_from_step: int | None = None,
) -> _TrainingTelemetry | None:
    """Open the rank-zero step telemetry stream when `--telemetry` is configured."""
    selector = getattr(args, "telemetry_gradient_names", None)
    if args.telemetry is None:
        if selector is not None:
            raise ValueError("--telemetry-gradient-names requires --telemetry")
        return None
    if not (
        args.telemetry_start >= 0
        and 1 <= args.telemetry_steps <= 200
        and 0 <= args.telemetry_update_elements <= 4096
    ):
        raise ValueError("Invalid telemetry window or update sample size")
    if args.telemetry_start + args.telemetry_steps <= start_index:
        raise ValueError("Telemetry window ends before the training loop starts")
    selected = _resolve_gradient_parameters(model, selector) if selector is not None else []
    return _TrainingTelemetry(
        args,
        stage,
        start_index,
        optimizer,
        device,
        rank,
        world_size,
        dtype,
        checkpoint_tag,
        loss_contract,
        resumed_from_step,
        selected,
    )


class _TrainingTelemetry:
    """Rank-zero step telemetry recorder for grad norms, scaler skips, update deltas, and timings."""

    def __init__(
        self,
        args: Any,
        stage: str,
        start_index: int,
        optimizer: Any,
        device: Any,
        rank: int,
        world_size: int,
        dtype: Any,
        checkpoint_tag: str,
        loss_contract: str,
        resumed_from_step: int | None,
        selected: list[tuple[Any, dict[str, Any]]],
    ) -> None:
        import torch

        self.torch = torch
        self.output = None
        error: OSError | None = None
        if rank == 0:
            try:
                self.output = Path(args.telemetry).open("x", encoding="utf-8")  # noqa: SIM115
            except OSError as exc:
                error = exc
        if world_size > 1:
            import torch.distributed as dist

            opened = torch.tensor(int(error is None), device=device)
            dist.broadcast(opened, src=0)
            if not opened.item() and error is None:
                raise ValueError("Rank zero could not open the telemetry stream")
        if error is not None:
            raise error
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.cuda = device.type == "cuda"
        self.optimizer = optimizer
        self.start = args.telemetry_start
        self.stop = self.start + args.telemetry_steps
        self.metrics_dtype = torch.float32 if device.type == "mps" else torch.float64
        self.update_elements = args.telemetry_update_elements if rank == 0 else 0
        self.gradient_parameters = selected if rank == 0 else []
        self.named_gradient_sample: Any = None
        self.completed = 0
        self.loss_contract = loss_contract
        self.initial_index = start_index
        self.provenance = {
            "schema_version": 1,
            "tool": "telemetry",
            "scope": "measured",
            "stage": stage,
            "run_id": args.run,
            "source_revision": os.getenv("DIAGNOSTICS_SOURCE_REVISION"),
            "launch_id": uuid4().hex if rank == 0 else None,
            "resumed_from_step": resumed_from_step,
            "checkpoint_tag": checkpoint_tag,
            "initial_loop_index": start_index,
            "world_size": world_size,
            "device_type": device.type,
            "compute_dtype": str(dtype),
            "device_batch_size": getattr(args, "device_batch_size", None),
            "sequence_length": getattr(args, "max_seq_len", None),
            "torch_version": torch.__version__,
            "loss_contract": loss_contract,
        }
        self.group_shapes = [
            sorted(Counter(tuple(param.shape) for param in group["params"]).items())
            for group in optimizer.param_groups
        ]
        self.hook = optimizer.register_step_post_hook(self._completed_update)
        self.index = start_index
        self.before = 0
        self.loss_parts: list[tuple[Any, Any]] | None = None
        self.events: dict[str, list[tuple[Any, Any]]] | None = None
        self.host: Counter[str] = Counter()
        self.updates: list[Any] | None = None
        self._phase_start: float | None = None

    def _completed_update(self, *_: Any) -> None:
        self.completed += 1

    def begin(self, index: int) -> bool:
        """Start sampling step `index` if inside `[start, stop)`."""
        if index >= self.stop:
            self.close()
            self.loss_parts = self.events = self.updates = None
        if not self.start <= index < self.stop:
            return False
        self.index = index
        self.before = self.completed
        self.loss_parts = []
        self.events = {}
        self.host = Counter()
        self.updates = []
        self.named_gradient_sample = None
        self._phase_start = None
        return True

    def phase_start(self, name: str, *, event: bool = False) -> None:
        """Mark the start of a timed phase."""
        self._phase_start = perf_counter()
        if self.cuda and event and self.events is not None:
            start, end = (self.torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            self.events.setdefault(name, []).append((start, end))

    def phase_end(self, name: str, *, event: bool = False) -> None:
        """Mark the end of a timed phase."""
        if self.cuda and event and self.events is not None:
            self.events[name][-1][1].record()
        if self._phase_start is not None:
            self.host[name] += perf_counter() - self._phase_start

    def loss(self, mean: Any, targets: Any) -> None:
        """Accumulate a microbatch loss contribution under the stage loss contract."""
        if self.loss_parts is None:
            return
        if self.loss_contract == "all_next_tokens":
            count = targets.numel()
            self.loss_parts.append((mean.detach().to(self.metrics_dtype) * count, count))
        elif self.loss_contract == "cross_entropy_ignore_minus_one":
            count = (targets != -1).sum()
            self.loss_parts.append(((mean.detach().to(self.metrics_dtype) * count).masked_fill(count == 0, 0), count))

    def _l2(self, values: Any) -> Any:
        torch = self.torch
        if self.device.type != "mps" or not values.numel():
            return torch.linalg.vector_norm(values, dtype=self.metrics_dtype)
        values = values.float()
        scale = values.abs().amax()
        scale = torch.where(scale == 0, 1.0, scale)
        return torch.linalg.vector_norm(values / scale) * scale

    def _capture_named_gradients(self) -> None:
        torch = self.torch
        present, norms, counts = [], [], []
        for param, _ in self.gradient_parameters:
            grad = param.grad
            present.append(grad is not None)
            if grad is not None:
                detached = grad.detach()
                norms.append(self._l2(detached))
                counts.extend((detached.isfinite().sum(), detached.count_nonzero()))
        if not norms:
            self.named_gradient_sample = (present, None, None)
            return
        stacked_norms = torch.stack(norms)
        stacked_counts = torch.stack(counts).reshape(-1, 2)
        if self.device.type != "mps":
            stacked_norms = torch.cat((stacked_norms[:, None], stacked_counts), dim=1)
            stacked_counts = None
        self.named_gradient_sample = (present, stacked_norms, stacked_counts)

    def _named_gradient_stats(self) -> list[dict[str, Any]]:
        present, norms, counts = self.named_gradient_sample
        values: Any = iter(())
        if norms is not None:
            values = iter(norms.tolist())
            if counts is not None:
                values = ((norm, *pair) for norm, pair in zip(values, counts.tolist()))
        rows = []
        for (_, metadata), has_grad in zip(self.gradient_parameters, present):
            row = {**metadata, "grad_absent": not has_grad}
            norm = nonfinite = zero = None
            if has_grad:
                norm_val, finite_cnt, nonzero_cnt = next(values)
                norm = _finite(norm_val)
                nonfinite = metadata["elements"] - int(finite_cnt)
                zero = metadata["elements"] - int(nonzero_cnt)
            row.update(rank_local_pre_reduce_grad_l2=norm, grad_nonfinite_elements=nonfinite, grad_zero_elements=zero)
            rows.append(row)
        return rows

    def before_update(self) -> None:
        """Snapshot pre-step parameter slices and optional named gradient norms."""
        if self.gradient_parameters:
            self._capture_named_gradients()
        if not self.update_elements or self.updates is None:
            return
        torch = self.torch
        for group_idx, group in enumerate(self.optimizer.param_groups):
            if not group["params"]:
                continue
            param = group["params"][0].detach()
            if not param.is_contiguous() or not param.numel():
                continue
            sliced = param.view(-1)[: self.update_elements]
            grad = group["params"][0].grad
            grad_values = None
            if grad is not None and grad.is_contiguous():
                g_slice = grad.detach().view(-1)[: sliced.numel()]
                grad_values = torch.stack((self._l2(g_slice), (~g_slice.isfinite()).sum(), (g_slice == 0).sum()))
            self.updates.append((group_idx, sliced, sliced.to(dtype=self.metrics_dtype, copy=True), grad is None, grad_values))

    def _update_stats(self) -> list[dict[str, Any]]:
        if not self.updates:
            return []
        torch = self.torch
        values = torch.stack([
            torch.cat((
                torch.stack((self._l2(before), self._l2(param - before))),
                grad_values if grad_values is not None else torch.full((3,), float("nan"), device=self.device, dtype=self.metrics_dtype),
            ))
            for _, param, before, _, grad_values in self.updates
        ]).tolist()
        return [
            {
                "group": group_idx,
                "elements": before.numel(),
                "param_norm": _finite(row[0]),
                "update_norm": _finite(row[1]),
                "update_ratio": _finite(row[1] / row[0]) if row[0] else None,
                "grad_absent": grad_absent,
                "grad_norm": None if grad_values is None else _finite(row[2]),
                "grad_nonfinite": None if grad_values is None else int(row[3]),
                "grad_zeros": None if grad_values is None else int(row[4]),
            }
            for (group_idx, _, before, grad_absent, grad_values), row in zip(self.updates, values)
        ]

    def _write(self, record: dict[str, Any]) -> None:
        if self.output is not None:
            self.output.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            self.output.flush()

    def finish_terminal(self, *, loop_index: int | None = None, elapsed_seconds: float | None = None, extra: dict[str, Any] | None = None) -> None:
        """Write a terminal boundary record at the end of training."""
        if self.rank != 0 or self.output is None:
            return
        self._write({
            **self.provenance,
            "record_type": "terminal",
            "loop_index": self.index if loop_index is None else loop_index,
            "elapsed_seconds": None if elapsed_seconds is None else _finite(float(elapsed_seconds)),
            "completed_updates": self.completed,
            "extra": extra or {},
        })

    def finish(
        self,
        *,
        step_seconds: float | None = None,
        charged_positions: int | None = None,
        accumulation: int | None = None,
        scaler_enabled: bool | None = None,
        last_microbatch_loss: float | None = None,
        grad_norm: float | None = None,
        lr_multiplier: float | None = None,
        scaler: Any = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Finalize and flush the JSONL record for the current sampled step."""
        if self.rank != 0 or self.output is None or self.loss_parts is None:
            return
        if self.cuda:
            self.torch.cuda.synchronize(self.device)
        total_loss = sum((part[0] for part in self.loss_parts), self.torch.tensor(0.0, device=self.device, dtype=self.metrics_dtype))
        total_count = sum(int(part[1].item()) if hasattr(part[1], "item") else int(part[1]) for part in self.loss_parts)
        mean_loss = _finite(float(total_loss.item()) / total_count) if total_count > 0 else None
        cuda_ms = {
            name: round(sum(start.elapsed_time(end) for start, end in pairs), 4)
            for name, pairs in (self.events or {}).items()
        }
        record: dict[str, Any] = {
            **self.provenance,
            "record_type": "step",
            "loop_index": self.index,
            "step_completed": self.completed > self.before,
            "scaler_skipped": self.completed == self.before,
            "scaler_enabled": scaler_enabled if scaler_enabled is not None else (scaler is not None and scaler.is_enabled()),
            "scaler_scale": _finite(float(scaler.get_scale())) if scaler is not None and scaler.is_enabled() else None,
            "step_seconds": None if step_seconds is None else _finite(float(step_seconds)),
            "charged_positions": charged_positions,
            "accumulation": accumulation,
            "last_microbatch_loss": None if last_microbatch_loss is None else _finite(float(last_microbatch_loss)),
            "loss": mean_loss,
            "loss_tokens": total_count,
            "grad_norm": None if grad_norm is None else _finite(float(grad_norm)),
            "lr_multiplier": None if lr_multiplier is None else _finite(float(lr_multiplier)),
            "host_seconds": {name: round(val, 6) for name, val in self.host.items()},
            "cuda_ms": cuda_ms,
            "param_group_shapes": self.group_shapes,
            "updates": self._update_stats(),
        }
        if self.named_gradient_sample is not None:
            record["named_gradients"] = self._named_gradient_stats()
        if extra:
            record["extra"] = extra
        self._write(record)

    def close(self) -> None:
        """Close the telemetry file and detach the optimizer hook."""
        if self.hook is not None:
            self.hook.remove()
            self.hook = None
        if self.output is not None:
            self.output.close()
            self.output = None


def _summarize_telemetry_command(args: Any) -> dict[str, Any]:
    """Summarize a recorded JSONL telemetry file and/or training stdout log."""
    records: list[dict[str, Any]] = []
    sources: dict[str, Any] = {}
    if args.jsonl is not None:
        raw = args.jsonl.read_bytes()
        sources["jsonl"] = {"path": str(args.jsonl), "sha256": hashlib.sha256(raw).hexdigest()}
        records = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]

    log_steps: list[dict[str, Any]] = []
    if args.stdout_log is not None:
        raw_log = args.stdout_log.read_bytes()
        sources["stdout_log"] = {"path": str(args.stdout_log), "sha256": hashlib.sha256(raw_log).hexdigest()}
        for line in raw_log.decode("utf-8", errors="replace").splitlines():
            match = _STEP_LOG_RE.search(line)
            if match:
                loss_val = float(match.group(2))
                log_steps.append({"step": int(match.group(1)), "loss": _finite(loss_val)})

    if not records and not log_steps:
        raise ValueError("supply --jsonl and/or --stdout-log with at least one record")

    step_records = [row for row in records if row.get("record_type") == "step"]
    jsonl_losses = [row["loss"] for row in step_records if row.get("loss") is not None]
    stdout_losses = [row["loss"] for row in log_steps if row.get("loss") is not None]
    losses = jsonl_losses if jsonl_losses else stdout_losses
    nonfinite_jsonl = sum(1 for row in step_records if row.get("loss") is None)
    nonfinite_stdout = sum(1 for row in log_steps if row.get("loss") is None)
    nonfinite = nonfinite_jsonl + nonfinite_stdout
    skips = sum(1 for row in step_records if row.get("scaler_skipped"))
    return make_receipt(
        "telemetry",
        args.run_id,
        status="ok" if nonfinite == 0 else "failed",
        scope="derived_from_training_telemetry",
        sources=sources,
        step_record_count=len(step_records),
        scaler_skip_count=skips,
        nonfinite_loss_count=nonfinite,
        loss_min=min(losses) if losses else None,
        loss_max=max(losses) if losses else None,
        stdout_step_count=len(log_steps),
    )


def register(subparsers: Any) -> None:
    """Register the `telemetry` subcommand."""
    cmd = subparsers.add_parser("telemetry", help="summarize training telemetry JSONL or stdout logs")
    cmd.add_argument("--jsonl", type=Path)
    cmd.add_argument("--stdout-log", type=Path)
    cmd.set_defaults(handler=_summarize_telemetry_command)
