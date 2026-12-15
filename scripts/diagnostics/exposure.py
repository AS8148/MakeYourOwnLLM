"""Trace exact PT/SFT token exposure, lossless packing, and two-stream comparisons."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

from ._common import make_receipt, read_json, require, sha256_json, source_revision


@dataclass(frozen=True)
class Layout:
    """Training batch layout geometry."""

    seq_len: int
    microbatch: int
    world_size: int
    accumulation: int

    def __post_init__(self) -> None:
        if any(type(val) is not int or val <= 0 for val in asdict(self).values()):
            raise ValueError("layout dimensions must be positive integers")

    @property
    def positions_per_step(self) -> int:
        return self.seq_len * self.microbatch * self.world_size * self.accumulation


def _array_sha256(array: Any, dtype_label: str) -> str:
    little_endian = array.astype(array.dtype.newbyteorder("<"), copy=False)
    header = json.dumps([dtype_label, list(array.shape)], separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(header)
    digest.update(b"\0")
    digest.update(memoryview(little_endian).cast("B"))
    return digest.hexdigest()


def batch_digest(inputs: Any, targets: Any, *, stage: str, layout: Layout) -> dict[str, str | None]:
    """Hash a CPU batch tensor pair immediately before the dataloader reuses its buffer."""
    import torch

    require(stage in {"base", "sft"}, "only base and sft batch digests are supported")
    shape = (layout.microbatch, layout.seq_len)
    require(tuple(inputs.shape) == shape and tuple(targets.shape) == shape, f"expected tensor shape {shape}")
    expected_x = torch.int64 if stage == "base" else torch.int32
    require(inputs.dtype == expected_x and targets.dtype == torch.int64, "unexpected batch tensor dtypes")
    x_arr = inputs.detach().cpu().contiguous().numpy()
    y_arr = targets.detach().cpu().contiguous().numpy()
    mask = (y_arr != -1) if stage == "sft" else None
    return {
        "x": _array_sha256(x_arr, f"torch.{x_arr.dtype.name}"),
        "y": _array_sha256(y_arr, f"torch.{y_arr.dtype.name}"),
        "mask": _array_sha256(mask, "torch.bool") if mask is not None else None,
    }


def _parse_mixture_spec(spec: str) -> list[tuple[str, float]]:
    """Load a mixture from a JSON path or inline `source:weight,...` string."""
    from nanochat.dataset import load_mixture

    return load_mixture(spec)


def _resolve_start_batch(
    final_mixture: list[tuple[str, float]] | None,
    final_mixture_start: float | None,
    total_horizon: int,
    accumulation: int,
) -> int | None:
    require(
        (final_mixture is None) == (final_mixture_start is None),
        "--final-mixture and --final-mixture-start must be supplied together",
    )
    if final_mixture is None or final_mixture_start is None:
        return None
    require(
        math.isfinite(final_mixture_start) and 0.0 < final_mixture_start < 1.0,
        "--final-mixture-start must be a finite float strictly between 0 and 1",
    )
    return round(final_mixture_start * total_horizon) * accumulation


def _trace_pt_stream(
    tokenizer: Any,
    mixture: list[tuple[str, float]],
    layout: Layout,
    steps: int,
    *,
    packing: Literal["lossless", "bos_bestfit"],
    data_seed: int | None = None,
    final_mixture: list[tuple[str, float]] | None = None,
    final_mixture_start: float | None = None,
    horizon: int | None = None,
    source_paths: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Trace lossless or BOS-bestfit PT batches across all ranks, hashing each batch before buffer reuse."""
    from nanochat import dataloader

    batches_per_rank = steps * layout.accumulation
    total_horizon = steps if horizon is None else horizon
    start_batch = _resolve_start_batch(final_mixture, final_mixture_start, total_horizon, layout.accumulation)
    token_totals: Counter[str] = Counter()
    wrap_totals: Counter[str] = Counter()
    step_digests: list[list[dict[str, str | None]]] = [[] for _ in range(steps)]

    for rank in range(layout.world_size):
        with patch.object(dataloader, "get_dist_info", return_value=(layout.world_size > 1, rank, rank, layout.world_size)):
            if packing == "lossless":
                stream = dataloader.tokenizing_distributed_data_loader_with_state_lossless(
                    tokenizer,
                    layout.microbatch,
                    layout.seq_len,
                    mixture,
                    device="cpu",
                    data_seed=data_seed,
                    source_paths=source_paths,
                    final_mixture=final_mixture,
                    final_mixture_start_batch=start_batch,
                )
            else:
                stream = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
                    tokenizer,
                    layout.microbatch,
                    layout.seq_len,
                    "train",
                    mixture,
                    device="cpu",
                    data_seed=data_seed,
                    source_paths=source_paths,
                    final_mixture=final_mixture,
                    final_mixture_start_batch=start_batch,
                )
            last_state: dict[str, Any] | None = None
            with closing(stream):
                for batch_idx in range(batches_per_rank):
                    inputs, targets, state = next(stream)
                    digest = batch_digest(inputs, targets, stage="base", layout=layout)
                    step_digests[batch_idx // layout.accumulation].append(digest)
                    last_state = state
            if last_state is not None:
                token_key = "target_tokens" if packing == "lossless" else "tokens"
                for src, cnt in last_state[token_key].items():
                    token_totals[src] += int(cnt)
                if packing == "lossless":
                    for src, wraps in last_state["wraps"].items():
                        wrap_totals[src] += int(wraps)

    result: dict[str, Any] = {
        "packing": packing,
        "steps": steps,
        "layout": asdict(layout),
        "total_positions": steps * layout.positions_per_step,
    }
    if packing == "lossless":
        total_targets = sum(token_totals.values())
        shares = {src: (cnt / total_targets if total_targets else 0.0) for src, cnt in sorted(token_totals.items())}
        result["target_tokens_by_source"] = dict(sorted(token_totals.items()))
        result["target_shares_by_source"] = shares
        result["wraps_by_source"] = dict(sorted(wrap_totals.items()))
    else:
        result["fetched_tokens_by_source"] = dict(sorted(token_totals.items()))
    result["final_mixture_start_batch"] = start_batch
    result["stream_sha256"] = sha256_json(step_digests)
    result["step_digests"] = [sha256_json(step) for step in step_digests]
    return result


def _trace_lossless_pt(
    tokenizer: Any,
    mixture: list[tuple[str, float]],
    layout: Layout,
    steps: int,
    *,
    data_seed: int | None = None,
    final_mixture: list[tuple[str, float]] | None = None,
    final_mixture_start: float | None = None,
    horizon: int | None = None,
    source_paths: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Trace exact lossless PT batches across all ranks, hashing each batch before buffer reuse."""
    return _trace_pt_stream(
        tokenizer,
        mixture,
        layout,
        steps,
        packing="lossless",
        data_seed=data_seed,
        final_mixture=final_mixture,
        final_mixture_start=final_mixture_start,
        horizon=horizon,
        source_paths=source_paths,
    )


def _trace_bestfit_pt(
    tokenizer: Any,
    mixture: list[tuple[str, float]],
    layout: Layout,
    steps: int,
    *,
    data_seed: int | None = None,
    final_mixture: list[tuple[str, float]] | None = None,
    final_mixture_start: float | None = None,
    horizon: int | None = None,
    source_paths: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Trace BOS-bestfit PT batches across all ranks, hashing each batch before buffer reuse."""
    return _trace_pt_stream(
        tokenizer,
        mixture,
        layout,
        steps,
        packing="bos_bestfit",
        data_seed=data_seed,
        final_mixture=final_mixture,
        final_mixture_start=final_mixture_start,
        horizon=horizon,
        source_paths=source_paths,
    )


def _trace_sft(
    tokenizer: Any,
    dataset: Any,
    layout: Layout,
    steps: int,
    *,
    finite: bool = True,
) -> dict[str, Any]:
    """Trace exact packed SFT batches and supervised assistant target counts across all ranks."""
    from nanochat.sft_packing import SFTPackingState, sft_data_generator_bos_bestfit

    batches_per_rank = steps * layout.accumulation
    step_digests: list[list[dict[str, str | None]]] = [[] for _ in range(steps)]
    supervised_targets = 0
    padded_positions = 0
    clipped_examples = 0
    placed_examples = 0

    for rank in range(layout.world_size):
        state = SFTPackingState()

        def on_place(_index: int, _charged: int, _targets: int, truncated: bool) -> None:
            nonlocal clipped_examples, placed_examples
            placed_examples += 1
            if truncated:
                clipped_examples += 1

        stream = sft_data_generator_bos_bestfit(
            "train",
            dataset,
            tokenizer,
            seq_len=layout.seq_len,
            microbatch=layout.microbatch,
            rank=rank,
            world_size=layout.world_size,
            accumulation=layout.accumulation,
            num_iterations=steps,
            device="cpu",
            state=state,
            finite=finite,
            stage_placement=on_place,
        )
        with closing(stream):
            for batch_idx in range(batches_per_rank):
                batch = next(stream, None)
                if batch is None:
                    raise ValueError(f"SFT stream exhausted on rank {rank} at microbatch {batch_idx}")
                inputs, targets = batch
                digest = batch_digest(inputs, targets, stage="sft", layout=layout)
                step_digests[batch_idx // layout.accumulation].append(digest)
                supervised_targets += int((targets != -1).sum().item())
                padded_positions += int((targets == -1).sum().item())

    total_positions = steps * layout.positions_per_step
    return {
        "packing": "sft_bos_bestfit",
        "steps": steps,
        "layout": asdict(layout),
        "total_positions": total_positions,
        "supervised_targets": supervised_targets,
        "padded_positions": padded_positions,
        "supervised_fraction": round(supervised_targets / max(1, total_positions), 6),
        "placed_examples": placed_examples,
        "clipped_examples": clipped_examples,
        "stream_sha256": sha256_json(step_digests),
        "step_digests": [sha256_json(step) for step in step_digests],
    }


def compare_streams(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Compare two traced exposure receipts step-by-step and locate the first divergence."""
    left_steps = left.get("step_digests", [])
    right_steps = right.get("step_digests", [])
    shared = min(len(left_steps), len(right_steps))
    first_diff = next((idx for idx in range(shared) if left_steps[idx] != right_steps[idx]), None)
    exact_match = first_diff is None and len(left_steps) == len(right_steps)
    return {
        "exact_match": exact_match,
        "left_steps": len(left_steps),
        "right_steps": len(right_steps),
        "matched_prefix_steps": shared if first_diff is None else first_diff,
        "first_divergent_step": first_diff,
        "left_stream_sha256": left.get("stream_sha256"),
        "right_stream_sha256": right.get("stream_sha256"),
    }


def _resolve_tokenizer(base_dir: Path | None) -> Any:
    from nanochat.tokenizer import RustBPETokenizer, get_tokenizer

    if base_dir is not None:
        return RustBPETokenizer.from_directory(str(base_dir / "tokenizer"))
    return get_tokenizer()


def _exposure_pt_command(args: Any) -> dict[str, Any]:
    """Run the `exposure-pt` subcommand."""
    if args.base_dir is not None:
        os.environ["NANOCHAT_BASE_DIR"] = str(args.base_dir)
    tokenizer = _resolve_tokenizer(args.base_dir)
    mixture = _parse_mixture_spec(args.mixture)
    final_mixture = _parse_mixture_spec(args.final_mixture) if args.final_mixture else None
    layout = Layout(args.seq_len, args.microbatch, args.world_size, args.accumulation)
    tracer = _trace_lossless_pt if args.lossless_packing else _trace_bestfit_pt
    report = tracer(
        tokenizer,
        mixture,
        layout,
        args.steps,
        data_seed=args.data_seed,
        final_mixture=final_mixture,
        final_mixture_start=args.final_mixture_start,
        horizon=args.horizon,
    )
    return make_receipt(
        "exposure-pt",
        args.run_id,
        status="ok",
        scope="exact_pt_dataloader_trace",
        source_revision=source_revision(),
        stage="base",
        **report,
    )


def _exposure_sft_command(args: Any) -> dict[str, Any]:
    """Run the `exposure-sft` subcommand."""
    from tasks.registry import build_sft_mixture

    if args.base_dir is not None:
        os.environ["NANOCHAT_BASE_DIR"] = str(args.base_dir)
    tokenizer = _resolve_tokenizer(args.base_dir)
    train_ds, _, _ = build_sft_mixture(args.mixture, data_seed=args.data_seed)
    layout = Layout(args.seq_len, args.microbatch, args.world_size, args.accumulation)
    report = _trace_sft(tokenizer, train_ds, layout, args.steps, finite=True)
    return make_receipt(
        "exposure-sft",
        args.run_id,
        status="ok",
        scope="exact_sft_packing_trace",
        source_revision=source_revision(),
        stage="sft",
        **report,
    )


def _exposure_match_command(args: Any) -> dict[str, Any]:
    """Compare two `exposure-pt` or `exposure-sft` receipts."""
    left = read_json(args.left)
    right = read_json(args.right)
    comparison = compare_streams(left, right)
    return make_receipt(
        "exposure-match",
        args.run_id,
        status="ok" if comparison["exact_match"] else "failed",
        scope="exposure_stream_comparison",
        source_revision=source_revision(),
        stage=left.get("stage"),
        **comparison,
    )


def _replay_command(args: Any) -> dict[str, Any]:
    """Verify determinism by re-running a PT trace twice and checking identical digests."""
    first = _exposure_pt_command(args)
    second = _exposure_pt_command(args)
    comparison = compare_streams(first, second)
    return make_receipt(
        "replay",
        args.run_id,
        status="ok" if comparison["exact_match"] else "failed",
        scope="pt_dataloader_determinism_replay",
        source_revision=source_revision(),
        **comparison,
    )


def _add_pt_args(parser: Any) -> None:
    parser.add_argument("--mixture", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--microbatch", type=int, default=32)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument("--lossless-packing", action="store_true")
    parser.add_argument("--final-mixture")
    parser.add_argument("--final-mixture-start", type=float)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--base-dir", type=Path)


def register(subparsers: Any) -> None:
    """Register `exposure-pt`, `exposure-sft`, `exposure-match`, and `replay` subcommands."""
    pt = subparsers.add_parser("exposure-pt", help="trace exact PT token exposure and stream digests")
    _add_pt_args(pt)
    pt.set_defaults(handler=_exposure_pt_command)

    sft = subparsers.add_parser("exposure-sft", help="trace exact SFT packing and supervised target counts")
    sft.add_argument("--mixture", required=True)
    sft.add_argument("--steps", type=int, required=True)
    sft.add_argument("--seq-len", type=int, default=1024)
    sft.add_argument("--microbatch", type=int, default=32)
    sft.add_argument("--world-size", type=int, default=1)
    sft.add_argument("--accumulation", type=int, default=4)
    sft.add_argument("--data-seed", type=int, default=42)
    sft.add_argument("--base-dir", type=Path)
    sft.set_defaults(handler=_exposure_sft_command)

    match = subparsers.add_parser("exposure-match", help="compare two traced exposure receipts step-by-step")
    match.add_argument("--left", type=Path, required=True)
    match.add_argument("--right", type=Path, required=True)
    match.set_defaults(handler=_exposure_match_command)

    replay = subparsers.add_parser("replay", help="verify PT dataloader determinism across two identical traces")
    _add_pt_args(replay)
    replay.set_defaults(handler=_replay_command)
