"""Opt-in PT/SFT boundary receipts and native stdout analysis."""

import argparse
import hashlib
import itertools
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from time import perf_counter
from uuid import uuid4


def _finite(value):
    return value if math.isfinite(value) else None


def add_training_arguments(parser):
    parser.add_argument("--telemetry", help="Write bounded rank-zero step JSONL; must not already exist")
    parser.add_argument("--telemetry-start", type=int, default=0, help="First sampled zero-based loop index")
    parser.add_argument("--telemetry-steps", type=int, default=20, help="Consecutive attempts to sample (1–200)")
    parser.add_argument("--telemetry-update-elements", type=int, default=0,
                        help="Probe this many prefix elements of the first optimizer tensor per group on rank zero (0–4096)")
    parser.add_argument("--telemetry-gradient-names", default=argparse.SUPPRESS,
                        help="Record rank-zero accumulated unscaled gradients for exact comma-separated parameter names (requires --telemetry)")
    parser.add_argument("--consumed-receipts", help="Write rank-local used-batch receipts at saved checkpoint boundaries")
    parser.add_argument("--diagnostics-run-id", help="Bind measured telemetry and consumed batches to this run ID without enabling external logging")
    parser.add_argument("--consumed-max-steps", type=int, default=200, help="Bound consumed receipt recording to this many steps")


def _resolve_gradient_parameters(model, selector):
    names = selector.split(",")
    if any(not name or any(c.isspace() for c in name) for name in names) or len(set(names)) != len(names):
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
            # GPT shares large projections, not the gates attached to a logical slot.
            visits = (
                [i for i, source in enumerate(block_sources) if source == owner]
                if suffix.startswith(("attn.c_", "mlp.")) else [owner]
            )
        selected.append((param, {"name": name, "elements": param.numel(), "shape": tuple(param.shape),
                                 "physical_owner_layer": owner, "logical_layers": visits}))
    return selected


def open_training_telemetry(args, *, stage, start_index, optimizer, model, device, rank, world_size,
                            dtype, checkpoint_tag, loss_contract, resumed_from_step=None):
    selector = getattr(args, "telemetry_gradient_names", None)
    if args.telemetry is None:
        if selector is not None:
            raise ValueError("--telemetry-gradient-names requires --telemetry")
        return None
    if not (args.telemetry_start >= 0 and 1 <= args.telemetry_steps <= 200
            and 0 <= args.telemetry_update_elements <= 4096):
        raise ValueError("Invalid telemetry window or update sample size")
    if args.telemetry_start + args.telemetry_steps <= start_index:
        raise ValueError("Telemetry window ends before the training loop starts")
    selected = _resolve_gradient_parameters(model, selector) if selector is not None else ()
    return _TrainingTelemetry(args, stage, start_index, optimizer, device, rank, world_size,
                              dtype, checkpoint_tag, loss_contract, resumed_from_step, selected)


class _TrainingTelemetry:
    def __init__(self, args, stage, start_index, optimizer, device, rank, world_size, dtype,
                 checkpoint_tag, loss_contract, resumed_from_step, selected):
        import torch

        self.torch = torch
        self.output = None
        error = None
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
        self.metrics_dtype = torch.float32 if device.type == "mps" else torch.float64
        self.stop = self.start + args.telemetry_steps
        self.update_elements = args.telemetry_update_elements if rank == 0 else 0
        self.gradient_parameters = selected if rank == 0 else ()
        self.named_gradient_sample = None
        self.completed = 0
        self.loss_contract = loss_contract
        self.initial_index = start_index
        diagnostic_id = getattr(args, "diagnostics_run_id", None)
        self.provenance = {
            "schema_version": 1, "tool": "telemetry", "scope": "measured", "stage": stage,
            "run_id": diagnostic_id or args.run, "run_id_is_explicit": bool(diagnostic_id),
            "source_revision": os.getenv("DIAGNOSTICS_SOURCE_REVISION"),
            "launch_id": uuid4().hex if rank == 0 else None,
            "resumed_from_step": resumed_from_step,
            "checkpoint_tag": checkpoint_tag, "initial_loop_index": start_index,
            "world_size": world_size, "device_type": device.type, "compute_dtype": str(dtype),
            "device_batch_size": getattr(args, "device_batch_size", None),
            "sequence_length": getattr(args, "max_seq_len", None),
            "torch_version": torch.__version__, "loss_contract": loss_contract,
        }
        self.group_shapes = [sorted(Counter(tuple(p.shape) for p in group["params"]).items())
                             for group in optimizer.param_groups]
        # Standard GradScaler skips optimizer.step entirely on globally reduced found_inf.
        self.hook = optimizer.register_step_post_hook(self._completed_update)

    def _completed_update(self, *_):
        self.completed += 1

    def begin(self, index):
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

    def phase_start(self, name, *, event=False):
        self._phase_start = perf_counter()
        if self.cuda and event:
            start, end = (self.torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            self.events.setdefault(name, []).append((start, end))

    def phase_end(self, name, *, event=False):
        if self.cuda and event:
            self.events[name][-1][1].record()
        self.host[name] += perf_counter() - self._phase_start

    def loss(self, mean, targets):
        if self.loss_contract == "all_next_tokens":
            n = targets.numel()
            self.loss_parts.append((mean.detach().to(self.metrics_dtype) * n, n))
        elif self.loss_contract == "cross_entropy_ignore_minus_one":
            n = (targets != -1).sum()
            # A mean over zero targets is NaN; its token-sum contribution is exactly zero.
            self.loss_parts.append(((mean.detach().to(self.metrics_dtype) * n).masked_fill(n == 0, 0), n))

    def _l2(self, values):
        torch = self.torch
        if self.device.type != "mps" or not values.numel():
            return torch.linalg.vector_norm(values, dtype=self.metrics_dtype)
        # MPS has no FP64. Scale before squaring so representable norms
        # neither overflow nor underflow solely due to the reduction.
        values = values.float()
        scale = values.abs().amax()
        scale = torch.where(scale == 0, 1.0, scale)
        return torch.linalg.vector_norm(values / scale) * scale

    def _capture_named_gradients(self):
        # Only keep reduced scalars, never a view of the gradients after optimizer.step().
        torch = self.torch
        present, norms, counts = [], [], []
        for param, _ in self.gradient_parameters:
            grad = param.grad
            present.append(grad is not None)
            if grad is not None:
                grad = grad.detach()
                norms.append(self._l2(grad))
                counts.extend((grad.isfinite().sum(), grad.count_nonzero()))
        if not norms:
            self.named_gradient_sample = (present, None, None)
            return
        norms = torch.stack(norms)
        counts = torch.stack(counts).reshape(-1, 2)
        if self.device.type != "mps":
            # Pack exact integer counts and norms into one host transfer at finish().
            norms = torch.cat((norms[:, None], counts), dim=1)
            counts = None
        self.named_gradient_sample = (present, norms, counts)

    def _named_gradient_stats(self):
        present, norms, counts = self.named_gradient_sample
        values = iter(())
        if norms is not None:
            values = iter(norms.tolist())
            if counts is not None:
                values = ((norm, *pair) for norm, pair in zip(values, counts.tolist()))
        rows = []
        for (_, metadata), has_gradient in zip(self.gradient_parameters, present):
            row = {**metadata, "grad_absent": not has_gradient}
            norm, nonfinite, zero = None, None, None
            if has_gradient:
                norm, finite, nonzero = next(values)
                norm = _finite(norm)
                nonfinite = metadata["elements"] - int(finite)
                zero = metadata["elements"] - int(nonzero)
            row.update(rank_local_pre_reduce_grad_l2=norm, grad_nonfinite_elements=nonfinite,
                       grad_zero_elements=zero)
            rows.append(row)
        return rows

    def before_update(self):
        if self.gradient_parameters:
            # Training calls this after accumulation and optional unscale, before optimizer reduction.
            self._capture_named_gradients()
        if not self.update_elements:
            return
        torch = self.torch
        for i, group in enumerate(self.optimizer.param_groups):
            if not group["params"]:
                continue
            p = group["params"][0].detach()
            if not p.is_contiguous() or not p.numel():
                continue
            p = p.view(-1)[:self.update_elements]
            grad = group["params"][0].grad
            grad_values = None
            if grad is not None and grad.is_contiguous():
                g = grad.detach().view(-1)[:p.numel()]
                grad_values = torch.stack((self._l2(g), (~g.isfinite()).sum(), (g == 0).sum()))
            self.updates.append((i, p, p.to(dtype=self.metrics_dtype, copy=True), grad is None, grad_values))

    def _update_stats(self):
        if not self.updates:
            return []
        torch = self.torch
        values = torch.stack([
            torch.cat((torch.stack((self._l2(before), self._l2(p - before))),
                       grad if grad is not None else before.new_full((3,), float("nan"))))
            for _, p, before, _, grad in self.updates
        ]).tolist()
        return [
            {"group": i, "elements": p.numel(), "tensor_selector": "first parameter contiguous prefix",
             "weight_l2": _finite(w), "delta_l2": _finite(d),
             "delta_over_weight_l2": _finite(d / w) if w and math.isfinite(w) else None,
             "grad_absent": absent, "rank_local_pre_reduce_grad_l2": _finite(g),
             "grad_nonfinite_elements": int(nf) if math.isfinite(nf) else None,
             "grad_zero_elements": int(z) if math.isfinite(z) else None}
            for (i, p, _, absent, _), (w, d, g, nf, z) in zip(self.updates, values)
        ]

    def _rank_readings(self, values):
        if self.world_size == 1:
            return [values.tolist()]
        import torch.distributed as dist
        gathered = [self.torch.empty_like(values) for _ in range(self.world_size)]
        dist.all_gather(gathered, values)
        return self.torch.stack(gathered).tolist() if self.rank == 0 else None

    def _write(self, row):
        self.output.write(json.dumps(row, allow_nan=False) + "\n")
        self.output.flush()

    def finish_terminal(self):
        """Record the terminal validation/save boundary without counting an optimizer attempt."""
        names = ("stop_flag_reduce_host", "validation_bpb_host", "validation_suite_host",
                 "sample_generation_host", "checkpoint_host")
        readings = self._rank_readings(self.torch.tensor(
            [self.host.get(name, -1) for name in names], device=self.device))
        if readings is not None:
            self._write({**self.provenance, "record_type": "terminal", "status": "ok",
                         "loop_index": self.index, "attempted_updates": self.index,
                         "attempted_updates_since_launch": self.index - self.initial_index,
                         "completed_updates": None if self.initial_index else self.completed,
                         "completed_updates_since_launch": self.completed,
                         "timing": {name: max(vals) for name, vals in zip(names, zip(*readings)) if max(vals) >= 0}})

    def finish(self, *, step_seconds, charged_positions, accumulation, scaler_enabled,
               last_microbatch_loss, lr_multiplier):
        torch = self.torch
        with torch.no_grad():
            # Fixed layout across ranks, including phases (e.g. PT generation) owned by rank zero.
            timing = {"step_wall": step_seconds}
            for name in ("stop_flag_reduce_host", "validation_bpb_host", "validation_suite_host",
                         "sample_generation_host", "checkpoint_host", "pre_step_synchronize_host",
                         "forward_backward_host", "input_prefetch_host", "optimizer_host", "end_step_synchronize_host"):
                timing[name] = self.host.get(name, -1)
            if self.cuda:
                for name in ("forward_backward_host", "optimizer_host"):
                    timing[f"{name.removesuffix('_host')}_cuda_stream"] = (
                        sum(start.elapsed_time(end) for start, end in self.events.get(name, ())) / 1000)
            memory = None if not self.cuda else [torch.cuda.memory_allocated(self.device),
                                                 torch.cuda.memory_reserved(self.device),
                                                 torch.cuda.max_memory_allocated(self.device),
                                                 torch.cuda.max_memory_reserved(self.device)]
            loss_sum, count, empty = None, None, None
            if self.loss_parts:
                loss_sum = torch.stack([part[0] for part in self.loss_parts]).sum(
                    dtype=torch.float32 if self.device.type == "mps" else torch.float64)
                counts = [part[1] for part in self.loss_parts]
                if self.loss_contract == "all_next_tokens":
                    count, empty = sum(counts), counts.count(0)
                else:
                    counts = torch.stack(counts)
                    count, empty = counts.sum(), (counts == 0).sum()
            # Pack each sampled attempt into one transfer without adding a gradient collective.
            metrics = torch.tensor([*timing.values(), *(memory or []), 0, 0, 0], device=self.device,
                                   dtype=torch.float32 if self.device.type == "mps" else torch.float64)
            if loss_sum is not None:
                metrics[-3] = loss_sum
                metrics[-2] = count
                metrics[-1] = empty
            readings = self._rank_readings(metrics)
            if readings is None:
                return
            dt = max(r[0] for r in readings)
            total = sum(r[-2] for r in readings) if count is not None else None
            nats = _finite(sum(r[-3] for r in readings)) if count is not None else None
            empty_microbatches = int(sum(r[-1] for r in readings)) if empty is not None else None
            updated = self.completed != self.before
            groups = []
            for group, shapes in zip(self.optimizer.param_groups, self.group_shapes):
                groups.append({**{key: group[key] for key in ("kind", "lr", "initial_lr", "momentum", "weight_decay") if key in group},
                               "shapes": [{"shape": shape, "tensors": n} for shape, n in shapes],
                               "muon_lr_shape_factor": (max(1.0, shapes[0][0][-2] / shapes[0][0][-1]) ** 0.5
                                                        if shapes and group.get("kind") == "muon" else None)})
            row = {**self.provenance, "record_type": "step",
                   "status": ("ok" if total and nats is not None and not empty_microbatches
                              and math.isfinite(last_microbatch_loss) else "partial"),
                   "loop_index": self.index, "attempted_updates": self.index + 1,
                   "attempted_updates_since_launch": self.index - self.initial_index + 1,
                   "completed_updates": None if self.initial_index else self.completed,
                   "completed_updates_since_launch": self.completed, "optimizer_step_called": updated,
                   "scaler_enabled": scaler_enabled, "overflow": scaler_enabled and not updated,
                   "optimizer_call_state": ("executed" if updated else "skipped_overflow" if scaler_enabled else "not_executed"),
                   "empty_target_microbatches_rank_sum": empty_microbatches,
                   "accumulation": accumulation, "charged_positions": charged_positions,
                   "timing": {name: max(vals) for name, vals in zip(timing, zip(*readings)) if max(vals) >= 0},
                   "charged_positions_per_second": charged_positions / dt if dt > 0 else None,
                   "supervised_positions_per_second": total / dt if total is not None and dt > 0 else None,
                   "loss_nats_sum": nats, "valid_targets": int(total) if total is not None else None,
                   "loss_nats_per_target": nats / total if nats is not None and total else None,
                   "rank_zero_last_microbatch_loss_nats": _finite(last_microbatch_loss),
                   "lr_multiplier": lr_multiplier, "optimizer_groups": groups, "rank_zero_tensor_samples": self._update_stats(),
                   "cuda_memory_bytes_rank_max": None if memory is None else dict(zip(
                       ("allocated", "reserved", "process_peak_allocated", "process_peak_reserved"),
                       (int(max(r[i] for r in readings)) for i in range(len(timing), len(timing) + 4))))}
        if self.gradient_parameters:
            row["rank_zero_named_gradients"] = self._named_gradient_stats()
        self._write(row)

    def close(self):
        self.named_gradient_sample = None
        if self.hook is not None:
            self.hook.remove()
            self.hook = None
        if self.output is not None:
            self.output.close()
            self.output = None


_NATIVE = re.compile(r"^step (\d+)(?:/\d+)? \([^)]*\) \| loss: (\S+) \| lrm: (\S+) \| dt: (\S+)ms \| tok/sec: ([\d,]+)\b")


def _telemetry_command(args):
    paths = args.metrics or [args.log]
    if args.log and args.stage is None:
        raise ValueError("--log requires --stage (PT and SFT print different step indices)")
    rows, terminal, sources = [], [], []
    stage = args.stage
    revision = None
    identity = None
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for line in f:
                digest.update(line)
                if args.metrics and line.strip():
                    row = json.loads(line)
                    if (row.get("schema_version") != 1 or row.get("tool") != "telemetry"
                            or row.get("scope") != "measured" or not row.get("launch_id")
                            or row.get("record_type") not in {"step", "terminal"}
                            or type(row.get("loop_index")) is not int or row["loop_index"] < 0
                            or row.get("status") not in {"ok", "partial"}):
                        raise ValueError(f"Not a v1 measured step or terminal telemetry record: {path}")
                    if row.get("run_id_is_explicit") is True and row["run_id"] != args.run_id:
                        raise ValueError(f"Measured telemetry run ID does not match --run-id: {path}")
                    observed = (row["stage"], row["source_revision"], row["run_id"], row["checkpoint_tag"], row["launch_id"])
                    if ((stage is not None and stage != row["stage"]) or
                            (identity is not None and identity != observed)):
                        raise ValueError("Cannot combine distinct telemetry launches or lineages")
                    stage, revision = row["stage"], row["source_revision"]
                    identity = observed
                    (terminal if row.get("record_type") == "terminal" else rows).append(row)
                elif not args.metrics and (match := _NATIVE.match(line.decode(errors="replace"))):
                    index, loss, lr, milliseconds, rate = match.groups()
                    index = int(index) - (stage == "sft")  # PT prints before increment, SFT after
                    rows.append({"loop_index": index, "attempted_updates": index + 1, "completed_updates": None,
                                 "overflow": None, "native_loss_ema_nats": _finite(float(loss)),
                                 "native_lr_multiplier_rounded": float(lr), "rank_zero_wall_seconds": float(milliseconds) / 1000,
                                 "native_positions_per_second": int(rate.replace(",", ""))})
        sources.append({"path": str(path), "sha256": digest.hexdigest()})
    rows.sort(key=lambda row: row["loop_index"])
    if len({row["loop_index"] for row in rows}) != len(rows):
        raise ValueError("Duplicate telemetry loop index; analyze separate launches separately")
    if len(terminal) > 1 or (terminal and rows and terminal[0]["loop_index"] <= rows[-1]["loop_index"]):
        raise ValueError("Telemetry terminal boundary must be unique and follow all sampled attempts")
    timing = {}
    counts = None if not args.metrics else {
        "sampled_attempts": len(rows),
        "sampled_successful_optimizer_calls": sum(r["optimizer_step_called"] for r in rows),
        "sampled_overflow_skips": sum(r["overflow"] for r in rows),
    }
    first_lr_decrease = None
    if args.metrics:
        for a, b in itertools.pairwise(rows):
            if b["loop_index"] == a["loop_index"] + 1 and b["lr_multiplier"] < a["lr_multiplier"]:
                first_lr_decrease = b["loop_index"]
                break
    for label, keep in (("warmup", lambda i: i <= 10), ("steady_state", lambda i: i > 10)):
        window = [r for r in rows if keep(r["loop_index"])]
        if window:
            times = [r["timing"]["step_wall"] if args.metrics else r["rank_zero_wall_seconds"] for r in window]
            elapsed = sum(times)
            timing[label] = {"attempts": len(window), "step_wall_seconds_sum": elapsed,
                             "step_wall_seconds_mean": elapsed / len(window),
                             "step_wall_seconds_max": max(times),
                             "charged_positions_per_second": (sum(r["charged_positions"] for r in window) / elapsed
                                                              if args.metrics and elapsed else None)}
    measured_losses = [r for r in rows if args.metrics and r["loss_nats_sum"] is not None]
    loss_summary = None
    if measured_losses:
        targets = sum(r["valid_targets"] for r in measured_losses)
        nats = math.fsum(r["loss_nats_sum"] for r in measured_losses)
        loss_summary = {"attempts": len(measured_losses), "valid_targets": targets, "loss_nats_sum": nats,
                        "loss_nats_per_target": nats / targets if targets else None}
    return {"schema_version": 1, "tool": "telemetry", "run_id": args.run_id,
            "status": ("not_observed" if not (rows or terminal) else
                       "ok" if args.metrics and rows and all(r["status"] == "ok" for r in rows + terminal) else "partial"),
            "scope": "measured" if args.metrics else "derived", "stage": stage, "source_revision": revision,
            "timing": timing, "steps": rows, "terminal": terminal, "sources": sources, "update_counts": counts,
            "first_sampled_adjacent_lr_decrease_loop_index": first_lr_decrease,
            "launch_id": identity[-1] if identity else None, "source_run_id": identity[2] if identity else None,
            "measured_loss": loss_summary,
            "notes": ["Timing strata use loop index 0–10 vs 11+; compilation may extend beyond that split.",
                      "Measured rates use the slowest rank per attempt; stdout is rank zero only.",
                      "Host and CUDA-stream spans can overlap; CUDA spans include stream gaps, not a kernel sum.",
                      "Optimizer time includes internal reduction/gather and cannot separate them from optimizer work.",
                      "Terminal timing is emitted only if its loop boundary is inside the requested window.",
                      "Instrumented samples include observer overhead; do not use them as matched baseline timings.",
                      "Native loss is an EMA of rank-zero last-microbatch means, not a token-weighted mean.",
                      "An optimizer call is not proof of a nonzero parameter delta; resumed prior successful counts are unknown."]}


def register(subparsers):
    parser = subparsers.add_parser("telemetry", help="Summarize sampled PT/SFT telemetry or native stdout")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--metrics", type=Path, nargs="+")
    inputs.add_argument("--log", type=Path)
    parser.add_argument("--stage", choices=("base_train", "sft"))
    parser.set_defaults(handler=_telemetry_command)
