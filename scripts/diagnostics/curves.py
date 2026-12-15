"""Freeze held-out PT validation streams and score checkpoints along a curve."""

from __future__ import annotations

import math
import os
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

from ._common import (
    _cpu_offline_imports,
    load_checkpoint_model,
    make_receipt,
    read_json,
    require,
    sha256_file,
    sha256_json,
    source_revision,
)


def _domain_for_alias(alias: str) -> str:
    """Map a PT source alias to its domain bucket (`web`, `math`, `python`, or `other`)."""
    lower = alias.lower()
    if "fineweb" in lower or "web" in lower:
        return "web"
    if "math" in lower or "gsm" in lower:
        return "math"
    if "code" in lower or "python" in lower or "mbpp" in lower:
        return "python"
    return "other"


def _cache_dir(base_dir: Path | None) -> Path:
    if base_dir is not None:
        return base_dir
    return Path(os.environ.get("NANOCHAT_BASE_DIR") or Path.home() / ".cache/nanochat")


def _load_mixture_aliases(mixture_path: Path | None, aliases: list[str] | None) -> list[str]:
    if aliases:
        return list(dict.fromkeys(aliases))
    require(mixture_path is not None, "supply --mixture or --aliases")
    payload = read_json(mixture_path)
    if "sources" in payload and isinstance(payload["sources"], dict):
        return list(payload["sources"])
    if "pretrain" in payload and isinstance(payload["pretrain"], dict):
        return list(payload["pretrain"])
    return [key for key, value in payload.items() if isinstance(value, (int, float))]


def _collect_val_tokens(
    cache: Path,
    alias: str,
    tokenizer: Any,
    *,
    seq_len: int,
    max_sequences: int,
) -> dict[str, Any]:
    """Tokenize held-out validation parquet shards for `alias` into fixed-length windows."""
    import pyarrow.parquet as pq

    val_dir = cache / "data" / alias / "val"
    parquets = sorted(val_dir.glob("*.parquet"))
    require(bool(parquets), f"no validation parquet files found under {val_dir}")
    bos = tokenizer.get_bos_token_id()
    window = seq_len + 1
    sequences: list[list[int]] = []
    buffer: list[int] = []
    for path in parquets:
        pf = pq.ParquetFile(path)
        for rg_idx in range(pf.num_row_groups):
            texts = pf.read_row_group(rg_idx, columns=["text"]).column("text").to_pylist()
            for doc_tokens in tokenizer.encode(texts, prepend=bos, num_threads=2):
                buffer.extend(doc_tokens)
                while len(buffer) >= window and len(sequences) < max_sequences:
                    sequences.append(buffer[:window])
                    buffer = buffer[window:]
                if len(sequences) >= max_sequences:
                    break
            if len(sequences) >= max_sequences:
                break
        if len(sequences) >= max_sequences:
            break
    require(bool(sequences), f"validation alias {alias!r} produced zero {window}-token windows")
    return {
        "alias": alias,
        "domain": _domain_for_alias(alias),
        "sequence_count": len(sequences),
        "tokens": sequences,
    }


def _freeze_command(args: Any) -> dict[str, Any]:
    """Freeze per-alias held-out validation token streams for repeatable PT curve scoring."""
    from nanochat.tokenizer import RustBPETokenizer

    cache = _cache_dir(args.base_dir)
    tok_dir = cache / "tokenizer"
    tokenizer = RustBPETokenizer.from_directory(str(tok_dir))
    aliases = _load_mixture_aliases(args.mixture, args.aliases)
    streams = {
        alias: _collect_val_tokens(
            cache, alias, tokenizer, seq_len=args.seq_len, max_sequences=args.sequences_per_alias
        )
        for alias in aliases
    }
    return make_receipt(
        "checkpoint-curve-freeze",
        args.run_id,
        status="ok",
        scope="frozen_pt_validation_streams",
        source_revision=source_revision(),
        seq_len=args.seq_len,
        tokenizer_sha256=sha256_file(tok_dir / "tokenizer.pkl"),
        token_bytes_sha256=sha256_file(tok_dir / "token_bytes.pt"),
        stream_sha256=sha256_json(streams),
        streams=streams,
    )


def _score_stream(model: Any, sequences: list[list[int]], token_bytes: Any, device: Any, batch_size: int) -> dict[str, Any]:
    """Compute exact cross-entropy loss and bits-per-byte on a frozen token stream."""
    import torch
    import torch.nn.functional as F

    total_nats = 0.0
    total_bytes = 0
    total_tokens = 0
    with torch.inference_mode():
        for start in range(0, len(sequences), batch_size):
            batch = torch.tensor(sequences[start : start + batch_size], dtype=torch.long, device=device)
            inputs = batch[:, :-1]
            targets = batch[:, 1:]
            logits = model(inputs).float()
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
            t_bytes = token_bytes[targets.reshape(-1)]
            valid = t_bytes > 0
            total_nats += float(loss[valid].sum().item())
            total_bytes += int(t_bytes[valid].sum().item())
            total_tokens += int(valid.sum().item())
    bpb = (total_nats / (math.log(2.0) * total_bytes)) if total_bytes > 0 else None
    mean_loss = (total_nats / total_tokens) if total_tokens > 0 else None
    return {"bpb": bpb, "mean_loss": mean_loss, "scored_tokens": total_tokens, "scored_bytes": total_bytes}


def _curve_command(args: Any) -> dict[str, Any]:
    """Score one or more PT checkpoints on a frozen `checkpoint-curve-freeze` receipt."""
    import torch

    frozen = read_json(args.frozen)
    require(frozen.get("tool") == "checkpoint-curve-freeze", "expected a checkpoint-curve-freeze receipt")
    cache = _cache_dir(args.base_dir)
    device = torch.device(args.device)
    token_bytes = torch.load(cache / "tokenizer" / "token_bytes.pt", map_location=device, weights_only=True)

    points: list[dict[str, Any]] = []
    with ExitStack() as stack:
        if device.type == "cpu":
            stack.enter_context(_cpu_offline_imports())
        else:
            stack.enter_context(patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}))
        for ckpt_spec in args.checkpoint:
            ckpt_path, meta_path = (Path(part) for part in ckpt_spec.split(",", 1))
            model, meta = load_checkpoint_model(ckpt_path, meta_path, device)
            per_alias = {
                alias: _score_stream(model, stream["tokens"], token_bytes, device, args.batch_size)
                for alias, stream in frozen["streams"].items()
            }
            points.append({
                "checkpoint": str(ckpt_path),
                "metadata_sha256": sha256_file(meta_path),
                "step": meta.get("step"),
                "metrics": per_alias,
            })

    return make_receipt(
        "checkpoint-curve",
        args.run_id,
        status="ok",
        scope="measured_pt_checkpoint_curve",
        source_revision=source_revision(),
        frozen_stream_sha256=frozen.get("stream_sha256"),
        points=points,
    )


def register(subparsers: Any) -> None:
    """Register `checkpoint-curve-freeze` and `checkpoint-curve` subcommands."""
    freeze = subparsers.add_parser("checkpoint-curve-freeze", help="freeze held-out PT validation token streams")
    freeze.add_argument("--mixture", type=Path, help="PT mixture or data config JSON")
    freeze.add_argument("--aliases", nargs="+", help="explicit PT validation source aliases")
    freeze.add_argument("--base-dir", type=Path)
    freeze.add_argument("--seq-len", type=int, default=1024)
    freeze.add_argument("--sequences-per-alias", type=int, default=64)
    freeze.set_defaults(handler=_freeze_command)

    curve = subparsers.add_parser("checkpoint-curve", help="score PT checkpoints on frozen validation streams")
    curve.add_argument("--frozen", type=Path, required=True)
    curve.add_argument("--checkpoint", action="append", required=True, help="MODEL_PT,META_JSON pair")
    curve.add_argument("--base-dir", type=Path)
    curve.add_argument("--device", default="cpu")
    curve.add_argument("--batch-size", type=int, default=8)
    curve.set_defaults(handler=_curve_command)
