"""Verify and apply pinned terminal-occurrence weights to the native SFT stream."""

import argparse
import json
import math
import pickle
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from struct import pack

import torch
import torch.distributed as dist

from nanochat.datapipe import doc_key, read_manifest
from nanochat.tokenizer import RustBPETokenizer
from tasks.registry import TaskView


_SCHEMA = "sft-terminal-weight-v1"
_HORIZON = 128
_FIRST_UPDATE = 81
_RULES = {"off_integer_lattice", "below_zero"}
_SHA256 = re.compile(r"[0-9a-f]{64}").fullmatch
_DOC_KEY = re.compile(r"[0-9a-f]{40}").fullmatch
_ALIAS = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*").fullmatch


def add_terminal_weight_arguments(parser):
    parser.add_argument("--sft-terminal-weights", default=argparse.SUPPRESS,
                        help="pinned terminal-occurrence weighting artifact for the exact native SFT roster")
    parser.add_argument("--sft-terminal-weights-sha256", default=argparse.SUPPRESS,
                        help="SHA-256 of the exact terminal weighting artifact bytes")


def terminal_weight_options(args, *, explicit_roster):
    path = getattr(args, "sft_terminal_weights", None)
    digest = getattr(args, "sft_terminal_weights_sha256", None)
    if path is None and digest is None:
        return None
    if not path or not digest:
        raise ValueError("--sft-terminal-weights and --sft-terminal-weights-sha256 must be supplied together")
    if (not explicit_roster or hasattr(args, "train_view") or hasattr(args, "train_view_sha256")
            or args.consumed_receipts is not None):
        raise ValueError("SFT terminal weighting requires the explicit native --sft-roster, not legacy data options")
    if args.num_iterations != _HORIZON:
        raise ValueError(f"SFT terminal weighting requires --num-iterations={_HORIZON}")
    if (not (0 <= args.warmup_ratio < 1 and 0 < args.warmdown_ratio <= 1
             and args.warmup_ratio + args.warmdown_ratio <= 1)
            or args.final_lr_frac != 0 or not math.isfinite(args.init_lr_frac) or args.init_lr_frac <= 0):
        raise ValueError("SFT terminal weighting requires valid warmup/warmdown, positive initial LR and --final-lr-frac=0")
    return {"path": path, "expected_sha256": digest}


def require_terminal_weight_agreement(digest, *, error=None):
    """Every distributed rank calls this before any rank activates the optional plan."""
    local_error = None if error is None else f"{type(error).__name__}: {error}"
    states = [None] * dist.get_world_size()
    dist.all_gather_object(states, (digest, local_error))
    failures = [f"rank {rank}: {message}" for rank, (_, message) in enumerate(states) if message is not None]
    if failures:
        raise RuntimeError("SFT startup failed: " + "; ".join(failures))
    if any(rank_digest != digest for rank_digest, _ in states):
        raise ValueError("SFT terminal weighting presence and SHA-256 must agree across all ranks")


def batch_sha256(inputs, targets):
    """Digest one original shifted CPU batch: tagged int32 x/int64 y, shape, little-endian bytes."""
    if (inputs.ndim != 2 or inputs.shape != targets.shape or inputs.dtype != torch.int32
            or targets.dtype != torch.int64 or inputs.device.type != "cpu" or targets.device.type != "cpu"
            or not inputs.is_contiguous() or not targets.is_contiguous()):
        raise ValueError("SFT terminal batch hashing requires equal-shaped contiguous CPU int32 inputs and int64 targets")
    digest = sha256(b"sft-terminal-weight-batch-v1\0x:i32le\0y:i64le\0")
    digest.update(pack("<QQ", *inputs.shape))
    digest.update(memoryview(inputs.numpy().astype("<i4", copy=False)).cast("B"))
    digest.update(memoryview(targets.numpy().astype("<i8", copy=False)).cast("B"))
    return digest.hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("SFT terminal weighting JSON contains a duplicate object field")
        result[key] = value
    return result


def _fields(value, expected, context):
    if not isinstance(value, dict) or value.keys() != expected:
        raise ValueError(f"SFT terminal weighting has invalid {context} fields")
    return value


def _matches(value, pattern):
    return isinstance(value, str) and pattern(value) is not None


@dataclass(frozen=True)
class _Occurrence:
    index: int
    alias: str
    ordinal: int
    key: str
    row: int
    begin: int
    end: int
    removed: int
    rule: str


@dataclass(frozen=True)
class _Batch:
    row_batch_sha256: str
    original_targets: int
    occurrences: tuple[_Occurrence, ...]


class TerminalSFTWeights:
    def __init__(self, digest, roster_sha256, source_fingerprints, tokenizer_sha256, layout, batches):
        self.digest = digest
        self._roster_sha256 = roster_sha256
        self._source_fingerprints = source_fingerprints
        self._tokenizer_sha256 = tokenizer_sha256
        self._layout = layout
        self._batches = batches

    def require_positive_schedule(self, lr_multiplier):
        if lr_multiplier(1.0) != 0 or any(not (lr_multiplier(update / _HORIZON) > 0)
                                          for _, update, _ in self._batches):
            raise ValueError("SFT terminal weighting requires positive learning rate at selected updates and exact zero at update 128")

    def bind(self, dataset, *, tokenizer_path, layout):
        """Verify the resolved native stream and return the tokenizer from the exact pinned bytes."""
        if getattr(dataset, "roster_sha256", None) != self._roster_sha256:
            raise ValueError("SFT terminal weighting roster SHA-256 differs from the resolved explicit roster")
        if dataset.source_fingerprints != self._source_fingerprints:
            raise ValueError("SFT terminal weighting source fingerprints differ from the verified native roster")
        if layout != self._layout:
            raise ValueError("SFT terminal weighting layout differs from the resolved training layout")
        aliases = set()
        for batch in self._batches.values():
            for occurrence in batch.occurrences:
                if occurrence.index >= len(dataset):
                    raise ValueError("SFT terminal weighting occurrence is outside the explicit roster")
                task, row = dataset.locate(occurrence.index)
                while isinstance(task, TaskView):
                    row, task = task.source_index(row), task.task
                alias = Path(task.filepath).parent.name
                if (alias != occurrence.alias or row != occurrence.ordinal
                        or doc_key(task[row]) != occurrence.key):
                    raise ValueError("SFT terminal weighting occurrence differs from its explicit roster locator")
                aliases.add(alias)
        for alias in aliases:
            manifest = read_manifest(alias, "sft")
            if (manifest is None or manifest.get("fingerprint") != self._source_fingerprints[alias]
                    or manifest.get("spec", {}).get("registry") != "tinygsm"):
                raise ValueError("SFT terminal weighting occurrences must use verified canonical TinyGSM sources")

        raw = Path(tokenizer_path).read_bytes()
        if sha256(raw).hexdigest() != self._tokenizer_sha256:
            raise ValueError("SFT terminal weighting tokenizer SHA-256 differs from the native tokenizer asset")
        return RustBPETokenizer(pickle.loads(raw), "<|bos|>")

    def transform(self, rank, update, micro, inputs, targets):
        batch = self._batches.get((rank, update, micro))
        if batch is None:
            return None
        context = f"rank {rank}, update {update}, microbatch {micro} (zero-based)"
        if batch_sha256(inputs, targets) != batch.row_batch_sha256:
            raise ValueError(f"SFT terminal weighting original shifted batch SHA-256 mismatch at {context}")
        mask = targets.numpy() != -1
        if int(mask.sum()) != batch.original_targets:
            raise ValueError(f"SFT terminal weighting original target count mismatch at {context}")
        # Check every interval before making any changes to this batch.
        for occurrence in batch.occurrences:
            row, begin, end = occurrence.row, occurrence.begin, occurrence.end
            if int(mask[row, begin:end].sum()) != occurrence.removed:
                raise ValueError(f"SFT terminal weighting removed target count mismatch at {context}, row {row}")
            if mask[row, end:].any():
                raise ValueError(f"SFT terminal weighting occurrence is not terminal at {context}, row {row}")
        for occurrence in batch.occurrences:
            targets[occurrence.row, occurrence.begin:occurrence.end].fill_(-1)
        return batch.original_targets

    def exposure_summary(self, original_targets):
        """Report weighting separately after the exact horizon, when every planned batch has been verified and paid."""
        removed = sum(occurrence.removed for batch in self._batches.values() for occurrence in batch.occurrences)
        return {"sft_terminal_weights_sha256": self.digest, "original_assistant_targets": original_targets,
                "suppressed_assistant_targets": removed, "effective_assistant_targets": original_targets - removed}


def load_terminal_weights(path, expected_sha256):
    if not _matches(expected_sha256, _SHA256):
        raise ValueError("SFT terminal weights SHA-256 must be 64 lowercase hexadecimal characters")
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("SFT terminal weights SHA-256 differs from --sft-terminal-weights-sha256")
    plan = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    _fields(plan, {"schema", "roster_sha256", "source_fingerprints", "tokenizer_sha256", "layout",
                   "proof_sha256", "batches"}, "artifact")
    if plan["schema"] != _SCHEMA:
        raise ValueError(f"SFT terminal weighting artifact must use schema {_SCHEMA}")
    if not all(_matches(plan[field], _SHA256) for field in ("roster_sha256", "tokenizer_sha256", "proof_sha256")):
        raise ValueError("SFT terminal weighting requires full roster, tokenizer and proof SHA-256 pins")
    sources = plan["source_fingerprints"]
    if (not isinstance(sources, dict) or not sources
            or any(not _matches(alias, _ALIAS) or not _matches(pin, _SHA256) for alias, pin in sources.items())):
        raise ValueError("SFT terminal weighting requires source fingerprint pins by native alias")
    layout = _fields(plan["layout"], {"seq_len", "microbatch", "batch_size", "world_size", "num_iterations"}, "layout")
    if (any(type(value) is not int or value <= 0 for value in layout.values())
            or layout["seq_len"] < 2 or layout["num_iterations"] != _HORIZON):
        raise ValueError("SFT terminal weighting requires a positive layout and 128 exact first-epoch updates")
    seq_len, microbatch, world_size = (layout[name] for name in ("seq_len", "microbatch", "world_size"))
    accumulation, remainder = divmod(layout["batch_size"], microbatch * world_size)
    if not accumulation or remainder:
        raise ValueError("SFT terminal weighting batch size must be a positive multiple of microbatch x world size")
    if not isinstance(plan["batches"], list) or not plan["batches"]:
        raise ValueError("SFT terminal weighting requires a nonempty list of selected batches")

    batches, indices, digests = {}, set(), set()
    for batch in plan["batches"]:
        _fields(batch, {"rank", "update", "micro", "row_batch_sha256", "original_targets", "occurrences"}, "batch")
        rank, update, micro, original = (batch[name] for name in ("rank", "update", "micro", "original_targets"))
        if (any(type(value) is not int for value in (rank, update, micro, original))
                or not (0 <= rank < world_size and _FIRST_UPDATE <= update < _HORIZON and 0 <= micro < accumulation
                        and 0 < original <= microbatch * seq_len)):
            raise ValueError("SFT terminal weighting has out-of-scope batch coordinates or original target count")
        batch_key, digest = (rank, update, micro), batch["row_batch_sha256"]
        if not _matches(digest, _SHA256) or batch_key in batches or digest in digests:
            raise ValueError("SFT terminal weighting requires unique batch coordinates and batch SHA-256 pins")
        digests.add(digest)
        if not isinstance(batch["occurrences"], list) or not batch["occurrences"]:
            raise ValueError("SFT terminal weighting requires a nonempty list of occurrences per selected batch")
        occurrences = []
        last_row, removed = -1, 0
        for value in batch["occurrences"]:
            _fields(value, {"index", "alias", "ordinal", "key", "row", "begin", "end", "removed", "rule"}, "occurrence")
            occurrence = _Occurrence(**value)
            if (any(type(x) is not int for x in (occurrence.index, occurrence.ordinal, occurrence.row,
                                                 occurrence.begin, occurrence.end, occurrence.removed))
                    or not (occurrence.index >= 0 and occurrence.index % world_size == rank and occurrence.ordinal >= 0
                            and last_row < occurrence.row < microbatch and 0 <= occurrence.begin < occurrence.end <= seq_len
                            and 0 < occurrence.removed <= occurrence.end - occurrence.begin)
                    or not isinstance(occurrence.alias, str) or occurrence.alias not in sources
                    or not _matches(occurrence.key, _DOC_KEY) or not isinstance(occurrence.rule, str)
                    or occurrence.rule not in _RULES or occurrence.index in indices):
                raise ValueError("SFT terminal weighting has invalid, unsorted or duplicate terminal occurrences")
            occurrences.append(occurrence)
            indices.add(occurrence.index)
            last_row = occurrence.row
            removed += occurrence.removed
        if removed > original:
            raise ValueError("SFT terminal weighting removes more than the original target count")
        batches[batch_key] = _Batch(digest, original, tuple(occurrences))

    return TerminalSFTWeights(expected_sha256, plan["roster_sha256"], sources, plan["tokenizer_sha256"], layout, batches)


def terminal_weighted_loss(forward, inputs, targets, original_targets):
    """Preserve each surviving coefficient, including graph-connected zero for an all-masked batch."""
    return forward(inputs, targets, loss_reduction="sum") / original_targets
