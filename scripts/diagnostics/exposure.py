"""Stock loader tensor observations, explicit consumed receipts, and stream comparison."""

from bisect import bisect_right, insort
from collections import Counter, defaultdict, deque
from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import islice
import json
import math
from pathlib import Path
import re
from unittest.mock import patch

from .runtime import sha256_file, source_revision
from scripts.mini_views import add_view_arguments, sft_qualified_cap, sft_train_view, view_for_args


@dataclass(frozen=True)
class Layout:
    seq_len: int
    microbatch: int
    world_size: int
    accumulation: int

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in asdict(self).values()):
            raise ValueError("layout dimensions must be positive integers")

    @property
    def positions_per_step(self):
        return self.seq_len * self.microbatch * self.world_size * self.accumulation


def _json_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _hash_json(obj):
    return sha256(_json_bytes(obj)).hexdigest()


def _sha_valid(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _array_sha256(array, dtype):
    # Include dtype and shape so identical bytes with different layouts hash differently.
    # Hash before the stock PT loader reuses its X/Y storage.
    little_endian = array.astype(array.dtype.newbyteorder("<"), copy=False)
    h = sha256(_json_bytes([dtype, list(array.shape)]))
    h.update(b"\0")
    h.update(memoryview(little_endian).cast("B"))
    return h.hexdigest()


def _batch_layout_check(inputs, targets, stage, layout):
    import torch

    if stage not in {"base", "sft"}:
        raise ValueError("only base and sft batch digests are supported")
    shape = (layout.microbatch, layout.seq_len)
    if tuple(inputs.shape) != shape or tuple(targets.shape) != shape:
        raise ValueError(f"batch tensors must both have shape {shape}")
    if inputs.dtype != (torch.int64 if stage == "base" else torch.int32) or targets.dtype != torch.int64:
        raise ValueError("batch tensor dtypes differ from the stock stage layout")
    return shape


def _digest_cpu_batch(inputs, targets, stage):
    x, y = inputs.numpy(), targets.numpy()
    if x.min(initial=0) < 0 or y.min(initial=0) < (0 if stage == "base" else -1):
        raise ValueError("invalid input token or target sentinel")
    return _digest_arrays(x, y, y != -1 if stage == "sft" else None)


def _digest_arrays(x, y, mask):
    return {"x": _array_sha256(x, f"torch.{x.dtype.name}"), "y": _array_sha256(y, f"torch.{y.dtype.name}"),
            "mask": _array_sha256(mask, "torch.bool") if mask is not None else None}


def batch_digest(inputs, targets, *, stage, layout):
    _batch_layout_check(inputs, targets, stage, layout)
    return _digest_cpu_batch(inputs.detach().cpu().contiguous(), targets.detach().cpu().contiguous(), stage)


def _best_fit(buffer, remaining):
    # Entries are (tokens, metadata). Stable ties select the earliest buffer entry.
    best, shortest, best_length, shortest_length = None, 0, 0, math.inf
    for i, (tokens, _) in enumerate(buffer):
        length = len(tokens)
        if length == remaining:
            return i, None
        if best_length < length < remaining:
            best, best_length = i, length
        if length < shortest_length:
            shortest, shortest_length = i, length
    return best, shortest


class _PTBuffer:
    """Active lengths in order; insertion order matters only within a length."""

    def __init__(self):
        self._lengths = []
        self._buckets = {}
        self._size = 0

    def __len__(self):
        return self._size

    def __iter__(self):
        # Snapshots only count buffered records and tokens by source.
        for bucket in self._buckets.values():
            yield from bucket

    def append(self, entry):
        length = len(entry[0])
        bucket = self._buckets.get(length)
        if bucket is None:
            bucket = self._buckets[length] = deque()
            insort(self._lengths, length)
        bucket.append(entry)
        self._size += 1

    def take(self, remaining):
        # With no fit, stock PT crops the shortest, breaking ties the same way.
        index = max(0, bisect_right(self._lengths, remaining) - 1)
        length = self._lengths[index]
        bucket = self._buckets[length]
        entry = bucket.popleft()
        if not bucket:
            self._lengths.pop(index)
            del self._buckets[length]
        self._size -= 1
        return entry


class _Attribution:
    def __init__(self):
        self.sources = defaultdict(Counter)
        self.touch = defaultdict(Counter)
        self.complete = defaultdict(set)
        self.partial = defaultdict(set)
        self.fetched = sha256()
        self.transitions = Counter()

    def digest_fetch(self, source, locator, content):
        self.fetched.update(_json_bytes([source, locator, content]))
        self.fetched.update(b"\n")

    def place(self, source, locator, complete):
        self.touch[source][locator] += 1
        (self.complete if complete else self.partial)[source].add(locator)

    def snapshot(self, buffer):
        pending = defaultdict(Counter)
        for tokens, record in buffer:
            pending[record["source"]].update(buffered_records=1, buffered_tokens=len(tokens))
        return {
            name: {**c, "buffered_records": pending[name]["buffered_records"],
                   "buffered_tokens": pending[name]["buffered_tokens"],
                   "distinct_touched_locators": len(self.touch[name]),
                   "distinct_complete_locators": len(self.complete[name]),
                   "distinct_partial_locators": len(self.partial[name]),
                   "repeat_histogram": dict(sorted(Counter(self.touch[name].values()).items()))}
            for name, c in self.sources.items()
        }


def _pt_batches(tokenizer, mixture, layout, rank, resume, *, buffer_size=1000, tokenizer_batch_size=128,
                train_view=None, source_paths=None):
    """Capture and reconcile stock PT batches for one rank; trace_batches aligns ranks and applies horizons."""
    import numpy as np

    from nanochat import dataloader

    bos = tokenizer.get_bos_token_id()
    capacity = layout.seq_len + 1
    packed = np.empty((layout.microbatch, capacity), dtype=np.int64)
    source_fetches, captured = deque(), deque()
    buffer = _PTBuffer()
    attribution = _Attribution()
    initial = resume["tokens"] if resume else {}
    counts = {name: initial.get(name, 0) for name, _ in mixture}
    source_batches = dataloader._source_batches

    def record_source(name, *args, **kwargs):
        prev_group, offset = None, 0
        for texts, state in source_batches(name, *args, **kwargs):
            group = (state["epoch"], state["pq_idx"], state["rg_idx"])
            if group != prev_group:
                prev_group, offset = group, 0
            source_fetches.append((name, group, offset))
            offset += len(texts)
            yield texts, state

    class RecordingTokenizer:
        def get_bos_token_id(self):
            return bos

        def encode(self, texts, **kwargs):
            tokens = tokenizer.encode(texts, **kwargs)
            name, (_, file_index, row_group), offset = source_fetches.popleft()
            if len(tokens) != len(texts):
                raise ValueError("PT tokenizer dropped or inserted document rows")
            captured.append((name, tokens, file_index, row_group, offset,
                             [sha256(text.encode()).hexdigest() for text in texts]))
            return tokens

    loader = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit
    with (patch.object(dataloader, "get_dist_info", return_value=(layout.world_size > 1, rank, rank, layout.world_size)),
          patch.object(dataloader, "_source_batches", record_source),
          closing(loader(RecordingTokenizer(), layout.microbatch, layout.seq_len, "train", mixture,
                         tokenizer_batch_size=tokenizer_batch_size, device="cpu", resume_state_dict=resume,
                         buffer_size=buffer_size, **({"source_paths": source_paths} if source_paths is not None else {}))) as stream):
        for batch, (inputs, targets, state) in enumerate(stream, 1):
            for row_index in range(layout.microbatch):
                row = []
                previous = None
                while len(row) < capacity:
                    while len(buffer) < buffer_size:
                        if not captured:
                            raise ValueError(f"PT batch {batch}: reconstruction needed an unobserved stock refill")
                        name, token_lists, file_index, group, offset, content = captured.popleft()
                        total = sum(counts.values())
                        chosen = max(mixture, key=lambda nw: nw[1] * (total + 1) - counts[nw[0]])[0]
                        if name != chosen:
                            raise ValueError(f"PT batch {batch}: mixture refill differs from independent scheduler")
                        for j, (tokens, digest) in enumerate(zip(token_lists, content, strict=True)):
                            if not tokens or tokens[0] != bos:
                                raise ValueError("PT document missing BOS")
                            locator = ((file_index, group, offset + j) if train_view is None else
                                       train_view.pt_locator(name, file_index, group, offset + j, rank, layout.world_size))
                            buffer.append((tokens, {"source": name, "locator": locator}))
                            attribution.digest_fetch(name, locator, digest)
                            counts[name] += len(tokens)
                            attribution.sources[name].update(fetched_records=1, fetched_tokens=len(tokens))
                    start = len(row)
                    remaining = capacity - start
                    tokens, record = buffer.take(remaining)
                    name, locator = record["source"], record["locator"]
                    take = min(remaining, len(tokens))
                    end = start + take
                    row.extend(tokens if take == len(tokens) else tokens[:take])
                    attribution.place(name, locator, take == len(tokens))
                    counts_for_source = attribution.sources[name]
                    counts_for_source.update(placed_records=1, placed_tokens=take,
                                             input_positions=min(end, layout.seq_len) - start,
                                             target_positions=end - max(1, start),
                                             bos_input_positions=int(start < layout.seq_len),
                                             bos_target_positions=int(start > 0),
                                             cropped_records=int(take != len(tokens)),
                                             discarded_crop_tokens=len(tokens) - take,
                                             terminal_row_positions=int(end == capacity))
                    if previous is not None and previous != name:
                        attribution.transitions[(previous, name)] += 1
                    previous = name
                packed[row_index] = row
            if (not np.all(packed[:, 0] == bos) or not np.array_equal(packed[:, :-1], inputs.numpy())
                    or not np.array_equal(packed[:, 1:], targets.numpy())):
                raise ValueError(f"PT batch {batch}: reconstructed X/Y differs from stock tensors")
            if captured or source_fetches or state["tokens"] != counts:
                raise ValueError(f"PT batch {batch}: stock refills or token counters do not reconcile")
            yield inputs, targets, state, attribution, buffer, {}


def _tool_block_counts(ids, specials):
    result = Counter()
    active = None
    for token in ids:
        if token in (specials["python_start"], specials["output_start"]):
            active = "tool_calls" if token == specials["python_start"] else "forced_outputs"
        if active:
            result[f"{active}_tokens"] += 1
        if token in (specials["python_end"], specials["output_end"]) and active:
            result[f"{active}_complete_blocks"] += 1
            active = None
    if active:
        result[f"{active}_partial_blocks"] += 1
    return result


def _sft_batches(dataset, tokenizer, token_bytes, identify, layout, rank, num_iterations=-1, *, buffer_size=100):
    import numpy as np

    from nanochat.sft_packing import SFTPackingState, sft_data_generator_bos_bestfit

    bos = tokenizer.get_bos_token_id()
    specials = {name: tokenizer.encode_special(f"<|{name}|>") for name in
                ("assistant_end", "python_start", "python_end", "output_start", "output_end")}
    size, capacity = len(dataset), layout.seq_len + 1
    packed = np.empty((layout.microbatch, capacity), dtype=np.int64)
    masks = np.empty(packed.shape, dtype=np.bool_)
    shifted = np.empty((layout.microbatch, layout.seq_len), dtype=np.int64)
    captured, buffer = deque(), []
    attribution = _Attribution()
    packing = SFTPackingState()
    totals = Counter()
    cursor = rank

    class RecordingTokenizer:
        def get_bos_token_id(self):
            return bos

        def render_conversation(self, conversation, max_tokens):
            nonlocal cursor
            # The fixed renderer tokenizes all messages before slicing. Asking for
            # an uncapped slice here adds no separate render call and observes truncation.
            ids, mask = tokenizer.render_conversation(conversation, max_tokens=None)
            if not ids or ids[0] != bos or len(ids) != len(mask) or mask[0] != 0 or any(x not in (0, 1) for x in mask):
                raise ValueError("SFT renderer returned invalid BOS/mask")
            source, locator = identify(cursor)
            cursor = (cursor + layout.world_size) % size
            cropped = len(ids) > max_tokens
            shortened, shift_mask = (ids[:max_tokens], mask[:max_tokens]) if cropped else (ids, mask)
            attribution.digest_fetch(source, locator, _hash_json(conversation))
            source_counts = attribution.sources[source]
            source_counts.update(fetched_records=1, fetched_tokens=len(shortened), rendered_full_tokens=len(ids))
            tags = _tool_block_counts(shortened, specials)
            cropped_supervised = cropped_ends = 0
            for i in range(max_tokens, len(ids)):
                cropped_supervised += mask[i]
                cropped_ends += ids[i] == specials["assistant_end"]
            tags.update(supervised_targets_cropped=cropped_supervised, assistant_ends_cropped=cropped_ends,
                        assistant_ends_placed=shortened.count(specials["assistant_end"]),
                        discarded_crop_tokens=len(ids) - len(shortened))
            captured.append((shortened, {"source": source, "locator": locator, "mask": shift_mask, "tags": tags}))
            return shortened, shift_mask

    with closing(sft_data_generator_bos_bestfit(
        "train", dataset, RecordingTokenizer(), seq_len=layout.seq_len, microbatch=layout.microbatch,
        rank=rank, world_size=layout.world_size, accumulation=layout.accumulation, num_iterations=num_iterations,
        device="cpu", state=packing, buffer_size=buffer_size, cache_rendered=False,
    )) as stream:
        for batch, (inputs, targets) in enumerate(stream, 1):
            for row_index in range(layout.microbatch):
                row, mask = [], []
                while len(row) < capacity:
                    while len(buffer) < buffer_size:
                        if not captured:
                            raise ValueError(f"SFT batch {batch}: independent replay needed an unobserved stock render")
                        buffer.append(captured.popleft())
                    remaining = capacity - len(row)
                    best, _ = _best_fit(buffer, remaining)
                    if best is None:
                        totals.update(pad_input_positions=remaining-1, pad_target_positions=remaining,
                                      rows_with_padding=1)
                        row.extend([bos] * remaining)
                        mask.extend([0] * remaining)
                        break
                    tokens, record = buffer.pop(best)
                    name, locator = record["source"], record["locator"]
                    start, end = len(row), len(row) + len(tokens)
                    row.extend(tokens)
                    mask.extend(record["mask"])
                    tags = record["tags"]
                    cropped = tags["discarded_crop_tokens"] > 0
                    attribution.place(name, locator, not cropped)
                    counts = attribution.sources[name]
                    supervised = positive_bytes = total_bytes = 0
                    placed_mask = record["mask"]
                    for token, valid in zip(tokens, placed_mask, strict=True):
                        if valid:
                            supervised += 1
                            size_in_bytes = token_bytes[token]
                            positive_bytes += size_in_bytes > 0
                            total_bytes += size_in_bytes
                    input_positions = min(end, layout.seq_len) - start
                    target_positions = end - max(start, 1)
                    supervised_inputs = supervised - (placed_mask[-1] if end == capacity else 0)
                    counts.update(tags)
                    counts.update(placed_records=1, cropped_records=int(cropped), placed_tokens=len(tokens),
                                  input_positions=input_positions, target_positions=target_positions,
                                  supervised_targets=supervised, masked_real_targets=target_positions - supervised,
                                  conditioning_inputs=input_positions - supervised_inputs,
                                  supervised_positive_byte_positions=positive_bytes, supervised_bytes=total_bytes)
                packed[row_index] = row
                masks[row_index] = mask
            shifted.fill(-1)
            np.copyto(shifted, packed[:, 1:], where=masks[:, 1:])
            if (not np.all(packed[:, 0] == bos) or not np.array_equal(packed[:, :-1], inputs.numpy())
                    or not np.array_equal(shifted, targets.numpy())):
                raise ValueError(f"SFT batch {batch}: independently shifted tokens/mask differ from stock X/Y")
            valid = np.count_nonzero(masks[:, 1:], axis=1)
            n_valid = int(valid.sum())
            totals.update(loss_valid_targets=n_valid, ignored_targets=shifted.size - n_valid,
                          empty_loss_rows=int(np.count_nonzero(valid == 0)))
            if captured:
                raise ValueError(f"SFT batch {batch}: stock rendered beyond independent replay")
            yield inputs, targets, asdict(packing), attribution, buffer, dict(totals)


def _snapshot(attribution, buffer, stage, totals, batches, layout):
    stats = attribution.snapshot(buffer)
    positions = batches * layout.microbatch * layout.seq_len
    summed = Counter()
    for name, row in stats.items():
        if row["fetched_records"] != row.get("placed_records", 0) + row["buffered_records"]:
            raise ValueError(f"{name}: fetched, placed and buffered records do not reconcile")
        parked = row.get("discarded_crop_tokens", 0) if stage == "base" else 0
        if row["fetched_tokens"] != row.get("placed_tokens", 0) + parked + row["buffered_tokens"]:
            raise ValueError(f"{name}: fetched, placed, discarded and buffered tokens do not reconcile")
        row["input_share_of_padded_positions"] = row.get("input_positions", 0) / positions
        row["target_share_of_padded_positions"] = row.get("target_positions", 0) / positions
        for key in ("input_positions", "target_positions", "supervised_targets"):
            summed[key] += row.get(key, 0)
    if (summed["input_positions"] + totals.get("pad_input_positions", 0) != positions or
            summed["target_positions"] + totals.get("pad_target_positions", 0) != positions or
            (stage == "sft" and summed["supervised_targets"] != totals["loss_valid_targets"]) or
            (stage == "sft" and totals["loss_valid_targets"] + totals["ignored_targets"] != positions)):
        raise ValueError("position, padding and target counts do not reconcile")
    return {"padded_input_positions": positions, "padded_target_positions": positions,
            "sources": stats, "fetched_content_sequence_sha256": attribution.fetched.hexdigest(),
            "cross_source_transitions": [[a, b, n] for (a, b), n in sorted(attribution.transitions.items())],
            **totals}


def trace_batches(*, stage, layout, horizon, max_batches, rank_factory, milestones=(), start_batch=1,
                  origin_step=0, include_lookahead=False):
    """Record what each loader rank emits. This does not show what training consumed."""
    endpoints = sorted(set(milestones) | {horizon})
    if (type(horizon) is not int or horizon <= 0 or type(max_batches) is not int or max_batches <= 0
            or not 1 <= start_batch <= max_batches or any(not 0 < m <= horizon for m in endpoints)):
        raise ValueError("require a positive horizon/batch cap and milestones within the requested horizon")
    limit = min(max_batches, horizon * layout.accumulation + int(stage == "sft" or include_lookahead))
    if start_batch > limit:
        raise ValueError("digest window starts after the trace limit")
    per_rank = {}
    for rank in range(layout.world_size):
        digests, checkpoints, first_stop = {}, {}, None
        with closing(rank_factory(rank)) as batches:
            for i, (inputs, targets, state, attribution, buffer, totals) in enumerate(islice(batches, limit), 1):
                if i >= start_batch:
                    digests[str(i + origin_step * layout.accumulation)] = batch_digest(inputs, targets, stage=stage, layout=layout)
                if stage == "sft" and state["last_step"] and first_stop is None:
                    first_stop = i
                if i % layout.accumulation == 0 and i // layout.accumulation in endpoints:
                    checkpoints[str(i // layout.accumulation + origin_step)] = _snapshot(attribution, buffer, stage, totals, i, layout)
            if not digests:
                raise ValueError(f"rank {rank} yielded no tensor digests in the requested window")
        terminal = checkpoints.get(str(i // layout.accumulation + origin_step)) if i % layout.accumulation == 0 else None
        if terminal is None:
            terminal = _snapshot(attribution, buffer, stage, totals, i, layout)
        per_rank[str(rank)] = {"batch_digests": digests, "batches_replayed": i, "first_stop_flag_batch": first_stop,
                               "horizons": checkpoints, "terminal_state": state,
                               "terminal_exposure": terminal}
    observed = min(item["batches_replayed"] for item in per_rank.values())
    stops = [item["first_stop_flag_batch"] for item in per_rank.values() if item["first_stop_flag_batch"] is not None]
    predicted = ((min(stops) - 1 + layout.accumulation - 1) // layout.accumulation) if stops else None
    trainable_steps = horizon if predicted is None else min(horizon, predicted)
    comparable_through = origin_step * layout.accumulation + min(observed, trainable_steps * layout.accumulation)
    projected = {str(end + origin_step): {"requested_padded_positions": end * layout.positions_per_step,
                                          "emitted_prefix_observed": observed >= end * layout.accumulation,
                                          "beyond_stock_stop": predicted is not None and end > predicted}
                 for end in endpoints}
    if include_lookahead:
        for end in endpoints:
            projected[str(end + origin_step)]["native_lookahead_observed"] = (
                start_batch <= end * layout.accumulation + 1 <= observed)
    for endpoint, evidence in projected.items():
        if not evidence["emitted_prefix_observed"]:
            continue
        totals = Counter()
        for rank in per_rank.values():
            snapshot = rank["horizons"][endpoint]
            totals.update({k: v for k, v in snapshot.items() if type(v) is int})
        evidence["observed_global_totals"] = dict(totals)
    return {"per_rank": per_rank, "min_batches_per_rank": observed,
            "digest_basis": "little-endian contiguous tensor bytes, dtype and shape; mask is Y != -1 for SFT",
            "first_retained_batch": start_batch + origin_step * layout.accumulation,
            "training_comparable_through_batch": comparable_through,
            "stock_sft_completed_loop_steps_inferred": predicted, "horizons": projected,
            "status": "ok" if all(row["emitted_prefix_observed"] and not row["beyond_stock_stop"]
                                  and row.get("native_lookahead_observed", True) for row in projected.values()) else "partial"}


class ConsumedReceipt:
    """Capture batches before buffer reuse and commit them after each loop step."""

    def __init__(self, *, stage, rank, layout, start_step, run_id, source_revision, inputs_sha256, train_view=None):
        if (stage not in {"base", "sft"} or not 0 <= rank < layout.world_size or type(start_step) is not int
                or start_step < 0 or not run_id or not source_revision or not _sha_valid(inputs_sha256)):
            raise ValueError("invalid consumed receipt identity")
        self.layout = layout
        self.identity = {"schema_version": 1, "basis": "consumed", "stage": stage, "layout": asdict(layout), "rank": rank,
                         "start_step": start_step, "run_id": run_id, "source_revision": source_revision,
                         "inputs_sha256": inputs_sha256}
        if train_view is not None:
            self.identity["train_view"] = train_view
        self._batches, self._pending = {}, []
        self._cuda_staging = None
        self._boundary = start_step

    def observe(self, inputs, targets):
        index = len(self._pending)
        if index >= self.layout.accumulation:
            raise ValueError("uncommitted consumed microbatches exceed accumulation")
        if inputs.is_cuda != targets.is_cuda or (index and inputs.is_cuda != (self._pending[0] is None)):
            raise ValueError("consumed tensor devices differ within the accumulation")
        stage = self.identity["stage"]
        if not inputs.is_cuda:
            self._pending.append(batch_digest(inputs, targets, stage=stage, layout=self.layout))
            return

        import torch

        shape = _batch_layout_check(inputs, targets, stage, self.layout)
        if inputs.device != targets.device:
            raise ValueError("consumed input and target CUDA devices differ")
        stream = torch.cuda.current_stream(inputs.device)
        if self._cuda_staging is None:
            storage = (self.layout.accumulation, *shape)
            self._cuda_staging = (torch.empty(storage, dtype=inputs.dtype, device="cpu", pin_memory=True),
                                  torch.empty(storage, dtype=targets.dtype, device="cpu", pin_memory=True),
                                  torch.cuda.Event(), stream)
        host_inputs, host_targets, done, staging_stream = self._cuda_staging
        if stream != staging_stream:
            raise ValueError("consumed CUDA tensors must use the same training stream")
        # Enqueue before the stock loader can overwrite its storage on this stream.
        host_inputs[index].copy_(inputs, non_blocking=True)
        host_targets[index].copy_(targets, non_blocking=True)
        self._pending.append(None)
        if len(self._pending) == self.layout.accumulation:
            done.record(stream)

    def observe_staged(self, digest):
        if len(self._pending) >= self.layout.accumulation:
            raise ValueError("uncommitted consumed microbatches exceed accumulation")
        self._pending.append(digest)

    def complete(self, step):
        if step != self._boundary + 1 or len(self._pending) != self.layout.accumulation:
            raise ValueError("completed step skips a boundary or lacks exactly one accumulation")
        if self._pending[0] is None:
            inputs, targets, done, _ = self._cuda_staging
            done.synchronize()
            for i in range(self.layout.accumulation):
                self._pending[i] = _digest_cpu_batch(inputs[i], targets[i], self.identity["stage"])
        for i, digest in enumerate(self._pending, self._boundary * self.layout.accumulation + 1):
            self._batches[str(i)] = digest
        self._pending.clear()
        self._boundary = step

    def artifact(self, *, checkpoint_meta_sha256, lookahead_batch_digest=None):
        if not _sha_valid(checkpoint_meta_sha256):
            raise ValueError("receipt must bind checkpoint metadata")
        if self._pending or self._boundary == self.identity["start_step"]:
            raise ValueError("receipt must end at a nonempty completed boundary")
        artifact = {**self.identity, "completed_step": self._boundary,
                    "checkpoint_meta_sha256": checkpoint_meta_sha256, "batch_digests": self._batches.copy()}
        if "train_view" in self.identity:
            _validate_batch_digest(lookahead_batch_digest, self.identity["stage"])
            artifact["lookahead_batch_digest"] = lookahead_batch_digest
        return artifact


def _validate_batch_digest(digest, stage):
    if (not isinstance(digest, dict) or len(digest) != 3 or "mask" not in digest
            or not _sha_valid(digest.get("x")) or not _sha_valid(digest.get("y"))):
        raise ValueError("malformed tensor digest")
    if (stage == "base" and digest["mask"] is not None) or (stage == "sft" and not _sha_valid(digest["mask"])):
        raise ValueError("invalid mask digest for the stage")


def _consumed_capture(receipts, *, layout, stage, run_id, revision, checkpoint,
                      inputs_sha256=None, emitted_per_rank=None, train_view=None):
    """Validate each rank capture. Retain its digests only if no emitted trace is available for comparison."""
    step = checkpoint["step"]
    if (not _sha_valid(checkpoint.get("meta_sha256"))
            or (inputs_sha256 is not None and not _sha_valid(inputs_sha256))):
        raise ValueError("consumed receipts require input and checkpoint metadata digests")
    same = {"schema_version": 1, "basis": "consumed", "stage": stage, "layout": asdict(layout),
            "run_id": run_id, "source_revision": revision, "completed_step": step,
            "checkpoint_meta_sha256": checkpoint["meta_sha256"]}
    roster, ranks, start_step, view_id = {}, set(), None, train_view
    for receipt in receipts:
        rank, start = receipt.get("rank"), receipt.get("start_step")
        inputs = receipt.get("inputs_sha256")
        if inputs_sha256 is None:
            inputs_sha256 = inputs
        if not ranks and emitted_per_rank is None:
            view_id = receipt.get("train_view")
        if (any(receipt.get(key) != value for key, value in same.items())
                or not _sha_valid(inputs) or inputs != inputs_sha256 or receipt.get("train_view") != view_id):
            raise ValueError("consumed receipt identity, provenance or checkpoint boundary differs")
        if type(rank) is not int or not 0 <= rank < layout.world_size or rank in ranks:
            raise ValueError("invalid or duplicate consumed rank")
        if type(start) is not int or not 0 <= start < step:
            raise ValueError("invalid receipt start boundary")
        if start_step is not None and start != start_step:
            raise ValueError("consumed receipts must cover every rank and agree on the start step")
        start_step = start
        ranks.add(rank)
        actual = receipt.get("batch_digests", {})
        first, end = start * layout.accumulation + 1, step * layout.accumulation + 1
        if not isinstance(actual, dict) or len(actual) != end - first:
            raise ValueError(f"rank {rank}: incomplete, extra (possibly prefetched), or unobserved consumed batches")
        emitted = emitted_per_rank[str(rank)]["batch_digests"] if emitted_per_rank is not None else None
        if view_id is not None:
            lookahead = receipt.get("lookahead_batch_digest")
            _validate_batch_digest(lookahead, stage)
            if emitted is not None and lookahead != emitted.get(str(end)):
                raise ValueError(f"rank {rank}: native lookahead digest differs from emitted trace")
        elif "lookahead_batch_digest" in receipt:
            raise ValueError("native lookahead requires a train view identity")
        for i in range(first, end):
            key = str(i)
            if key not in actual or emitted is not None and key not in emitted:
                raise ValueError(f"rank {rank}: incomplete, extra (possibly prefetched), or unobserved consumed batches")
            observed = actual[key]
            _validate_batch_digest(observed, stage)
            if emitted is not None and observed != emitted[key]:
                raise ValueError(f"rank {rank} batch {i}: consumed tensor/mask digest differs from emitted trace")
        if emitted is None:
            roster[rank] = actual
    if len(ranks) != layout.world_size:
        raise ValueError("consumed receipts must cover every rank and agree on the start step")
    summary = {"basis": "consumed", "start_step": start_step, "completed_step": step, "inputs_sha256": inputs_sha256,
               "padded_positions": (step - start_step) * layout.positions_per_step, "ranks": sorted(ranks)}
    if view_id is not None:
        summary.update(train_view=view_id, native_lookahead_batch=step * layout.accumulation + 1,
                       capture_point="native CPU transfer staging")
    return summary, roster


def _compare_fresh_captures(left, right, left_layout, right_layout):
    """Compare the common exposure prefix from captured tensor digests without rereading the corpus."""
    a, a_ranks = left
    b, b_ranks = right
    if a["start_step"] != 0 or b["start_step"] != 0:
        return {"result": "nonfresh_capture"}
    if left_layout != right_layout:
        return {"result": "incompatible_layout"}
    step = min(a["completed_step"], b["completed_step"])
    batches = step * left_layout.accumulation
    first = None
    for i in range(1, batches + 1):
        key = str(i)
        for rank in a["ranks"]:
            x, y = a_ranks[rank][key], b_ranks[rank][key]
            if x != y:
                first = {"batch": i, "rank": rank, "fields": [k for k in ("x", "y", "mask") if x[k] != y[k]]}
                break
        if first is not None:
            break
    inputs_identical = a["inputs_sha256"] == b["inputs_sha256"]
    return {"result": "mismatch" if first is not None else "match" if inputs_identical else "different_input_descriptors",
            "first_mismatch": first, "inputs_identical": inputs_identical, "completed_step": step,
            "batches_per_rank": batches, "padded_positions": step * left_layout.positions_per_step}


def verify_consumed(receipts, expected, checkpoint, *, checkpoint_user_config=None):
    layout = Layout(**expected["layout"])
    if not checkpoint or not _sha_valid(expected.get("inputs_sha256")):
        raise ValueError("consumed receipts require input and checkpoint metadata digests")
    inferred = expected["stream"].get("stock_sft_completed_loop_steps_inferred")
    if expected["stage"] == "sft" and inferred is not None and checkpoint["step"] > inferred:
        raise ValueError("consumed boundary falls after the stock SFT stopping boundary inferred from the trace")
    through = expected["stream"].get("training_comparable_through_batch")
    if through is not None and checkpoint["step"] * layout.accumulation > through:
        raise ValueError("consumed boundary exceeds the trace's comparable training prefix")
    view = expected.get("inputs", {}).get("train_view")
    run_id = expected["run_id"]
    if view is not None:
        config = checkpoint_user_config or {}
        run_id = config.get("diagnostics_run_id")
        if (not isinstance(run_id, str) or not run_id.strip()
                or config.get("train_view_sha256") != view["sha256"]):
            raise ValueError("viewed receipts require the checkpoint's diagnostics run ID and train view digest")
    summary, _ = _consumed_capture(
        receipts, layout=layout, stage=expected["stage"], run_id=run_id, revision=expected["source_revision"],
        checkpoint=checkpoint, inputs_sha256=expected["inputs_sha256"], emitted_per_rank=expected["stream"]["per_rank"],
        train_view=view)
    if view is not None:
        summary["run_id"] = run_id
    return dict(summary, claim="supplied rank boundary receipts match all covered emitted tensor/mask digests; not proof of update success or receipt origin")


def _stream_spans(artifact):
    stage = {"exposure-pt": "base", "exposure-sft": "sft"}.get(artifact.get("tool"))
    if artifact.get("schema_version") != 1 or stage is None or artifact.get("stage") != stage:
        raise ValueError("expected version-1 exposure artifacts with matching tool and stage")
    if artifact.get("status") not in {"ok", "partial"}:
        raise ValueError("cannot compare unobserved or failed exposure artifacts")
    layout = Layout(**artifact["layout"])
    ranks = artifact["stream"]["per_rank"]
    if ranks.keys() != {str(i) for i in range(layout.world_size)}:
        raise ValueError("exposure artifact rank roster differs from declared layout")
    spans = {}
    for rank, item in ranks.items():
        digests = item["batch_digests"]
        if not digests:
            raise ValueError("invalid batch index roster")
        first, last = math.inf, 0
        for key in digests:
            if not key.isdecimal() or (i := int(key)) < 1 or str(i) != key:
                raise ValueError("invalid batch index roster")
            if i < first:
                first = i
            if i > last:
                last = i
        if last - first + 1 != len(digests):
            raise ValueError("tensor digest index roster contains a gap")
        for digest in digests.values():
            _validate_batch_digest(digest, stage)
        spans[rank] = first, last
    return spans


def _bounded_end(first, last, through):
    if through is None or last <= through:
        return last
    return math.floor(through) if first <= through else first - 1


def compare_streams(left, right, *, through_batch=None):
    left_spans = _stream_spans(left)
    right_spans = left_spans if left is right else _stream_spans(right)
    if left["stage"] != right["stage"] or left["layout"] != right["layout"]:
        return {"result": "incompatible_layout", "first_mismatch": None, "common_batches_per_rank": {}}
    first, overlap, left_only, right_only, excluded = None, {}, {}, {}, {}
    left_stream, right_stream = left["stream"], right["stream"]
    left_through = left_stream.get("training_comparable_through_batch")
    right_through = right_stream.get("training_comparable_through_batch")
    if through_batch is not None:
        left_through = through_batch if left_through is None else min(through_batch, left_through)
        right_through = through_batch if right_through is None else min(through_batch, right_through)
    for rank, (a_start, a_end) in left_spans.items():
        b_start, b_end = right_spans[rank]
        # Each rank has a dense index span, so overlap and exclusions need no index sets.
        start = max(a_start, b_start)
        all_shared = max(0, min(a_end, b_end) - start + 1)
        a_end = _bounded_end(a_start, a_end, left_through)
        b_end = _bounded_end(b_start, b_end, right_through)
        end = min(a_end, b_end)
        shared = max(0, end - start + 1)
        overlap[rank] = shared
        excluded[rank] = all_shared - shared
        left_only[rank] = a_end - a_start + 1 - shared
        right_only[rank] = b_end - b_start + 1 - shared
        a = left_stream["per_rank"][rank]["batch_digests"]
        b = right_stream["per_rank"][rank]["batch_digests"]
        if a is b:
            continue
        rank_number = int(rank)
        if first is not None:
            end = min(end, first["batch"])
            if rank_number >= first["rank"] and end == first["batch"]:
                end -= 1
        for i in range(start, end + 1):
            key = str(i)
            x, y = a[key], b[key]
            if x != y:
                first = {"batch": i, "rank": rank_number, "fields": [k for k in ("x", "y", "mask") if x[k] != y[k]]}
                break
    outcome = ("mismatch" if first else "match" if all(overlap.values()) else
               "diagnostic_only" if any(excluded.values()) and not any(overlap.values()) else "no_overlap")
    return {"result": outcome, "first_mismatch": first, "common_batches_per_rank": overlap,
            "left_only_batches_per_rank": left_only, "right_only_batches_per_rank": right_only,
            "common_diagnostic_only_batches_excluded_per_rank": excluded,
            "inputs_identical": left.get("inputs_sha256") == right.get("inputs_sha256") and _sha_valid(left.get("inputs_sha256"))}


def _compare_native_lookahead(left, right, through_batch):
    """Compare the first uncharged batch separately from the common paid range."""
    if (through_batch is None or left["layout"] != right["layout"]
            or not all(artifact.get("inputs", {}).get("train_view") for artifact in (left, right))):
        return None
    batch = through_batch + 1
    l, r = (artifact["stream"]["per_rank"] for artifact in (left, right))
    missing, differences = [], []
    for rank in range(left["layout"]["world_size"]):
        a, b = (rows[str(rank)]["batch_digests"].get(str(batch)) for rows in (l, r))
        if a is None or b is None:
            missing.append(rank)
        elif a != b:
            differences.append(rank)
    return {"batch": batch, "missing_ranks": missing, "mismatched_ranks": differences,
            "result": "mismatch" if differences else "not_observed" if missing else "match"}


def _complete_prefix(comparison, through_batch, world_size):
    # Validated positive indices capped at N can share N batches only by covering 1 through N.
    return through_batch is not None and comparison["common_batches_per_rank"] == {
        str(rank): through_batch for rank in range(world_size)}


def _load_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)

def _load_json_with_sha256(path):
    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    text = raw.decode("utf-8")
    del raw
    return json.loads(text), digest



def _checkpoint(meta_path):
    path = Path(meta_path)
    meta, digest = _load_json_with_sha256(path)
    step = meta.get("step")
    if type(step) is not int or step < 0 or path.name != f"meta_{step:06d}.json":
        raise ValueError("metadata must be explicit meta_STEP.json and identify that step")
    model = path.with_name(f"model_{step:06d}.pt")
    siblings = sorted(p.name for p in path.parent.glob(f"optim_{step:06d}_rank*.pt"))
    return meta, {"step": step, "meta_sha256": digest,
                  "model_present": model.is_file(),
                  "optimizer_shards_present": siblings}


def _layout_check(meta, exposure):
    layout = Layout(**exposure["layout"])
    expected = {"max_seq_len": layout.seq_len, "device_batch_size": layout.microbatch,
                "batch_size": layout.microbatch * layout.world_size * layout.accumulation,
                "total_batch_size": layout.positions_per_step}
    if "world_size" in meta:
        expected["world_size"] = layout.world_size
    checks = {key: {"trace": value, "checkpoint": meta.get(key),
                    "matches": (meta[key] == value) if key in meta else None} for key, value in expected.items()}
    stages = meta.get("compute_ledger", {}).get("stages", [])
    last = stages[-1] if stages else {}
    stage_name = "base_train" if exposure["stage"] == "base" else "sft"
    checks["stage"] = {"trace": stage_name, "checkpoint": last.get("stage"),
                       "matches": (last["stage"] == stage_name) if last else None}
    kind = "pretrain" if exposure["stage"] == "base" else "sft"
    ledger_fingerprints = last.get("data", {}).get(kind)
    fingerprints = {k: v["fingerprint"] for k, v in exposure["inputs"]["sources"].items()}
    checks["source_fingerprints"] = {"trace": fingerprints, "checkpoint": ledger_fingerprints,
                                     "matches": ledger_fingerprints == fingerprints if ledger_fingerprints else None}
    checkpoint_mixture = meta.get("mixture") if kind == "pretrain" else meta.get("user_config", {}).get("mixture")
    trace_mixture = dict(exposure["inputs"]["mixture"]) if kind == "pretrain" else exposure["inputs"]["mixture"]
    # JSON object order is part of PT scheduling ties; check the order as well.
    mixture_matches = (list(trace_mixture.items()) == list(checkpoint_mixture.items()) if kind == "pretrain"
                       and isinstance(checkpoint_mixture, dict) else trace_mixture == checkpoint_mixture)
    checks["mixture"] = {"trace": trace_mixture, "checkpoint": checkpoint_mixture,
                         "matches": mixture_matches if checkpoint_mixture is not None else None}
    traced_view = exposure["inputs"].get("train_view")
    checkpoint_view = meta.get("user_config", {}).get("train_view_sha256")
    if traced_view is not None or checkpoint_view is not None:
        digest = traced_view["sha256"] if traced_view is not None else None
        checks["train_view_sha256"] = {"trace": digest, "checkpoint": checkpoint_view, "matches": digest == checkpoint_view}
    if kind == "sft":
        cap = meta.get("user_config", {}).get("num_iterations")
        traced_cap = exposure.get("stock_sft_num_iterations")
        checks["sft_num_iterations"] = {"trace": traced_cap, "checkpoint": cap,
                                        "matches": traced_cap == cap if cap is not None and traced_cap is not None else None}
    return checks


def _view_inputs(mixture, view, tokenizer_sha256, token_bytes_sha256):
    return {"mixture": mixture, "tokenizer_sha256": tokenizer_sha256, "token_bytes_sha256": token_bytes_sha256,
            "sources": view.source_descriptor(), "train_view": view.identity,
            "payload_scope": "authenticated parent train and compact file hashes from the immutable prepared view; "
                             "observed fetched document content separately hashed"}


def _read_inputs(stage, names, mixture, *, view=None):
    from nanochat.common import get_base_dir
    from nanochat.datapipe import source_root
    from nanochat.dataset import list_parquet_files

    kind = "pretrain" if stage == "base" else "sft"
    tok = Path(get_base_dir()) / "tokenizer"
    if view is not None:
        return _view_inputs(mixture, view, sha256_file(tok / "tokenizer.pkl"), sha256_file(tok / "token_bytes.pt"))
    sources = {}
    for name in dict.fromkeys(names):
        root = Path(source_root(name, kind))
        manifest = root / "manifest.json"
        declared, manifest_digest = _load_json_with_sha256(manifest)
        if not _sha_valid(declared.get("fingerprint")):
            raise ValueError(f"{name}: built manifest fingerprint is invalid")
        train = [Path(p) for p in list_parquet_files(name, "train")] if stage == "base" else [root / "train.jsonl"]
        if not train:
            raise ValueError(f"{name}: missing training payload")
        sources[name] = {"manifest_sha256": manifest_digest, "fingerprint": declared["fingerprint"],
                         "ordered_train_files": [{"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size} for p in train]}
    return {"mixture": mixture, "tokenizer_sha256": sha256_file(tok / "tokenizer.pkl"),
            "token_bytes_sha256": sha256_file(tok / "token_bytes.pt"), "sources": sources,
            "payload_scope": "manifest byte digests, declared fingerprints and file roster/byte sizes; observed fetched document content separately hashed; no full-payload audit"}


class _ConsumedWriter:
    def __init__(self, directory, receipt, stop_step, names, mixture, train_view):
        self.directory = directory
        self.receipt = receipt
        self.stop_step = stop_step
        self.names = names
        self.mixture = mixture
        self.train_view = train_view
        self._prefetched = None

    def stage_batch(self, inputs, targets, *, mask=None):
        if self.receipt._boundary < self.stop_step:
            if self._prefetched is not None:
                raise ValueError("native staging overwrote an uncommitted prefetched batch")
            stage = self.receipt.identity["stage"]
            _batch_layout_check(inputs, targets, stage, self.receipt.layout)
            self._prefetched = _digest_arrays(inputs.numpy(), targets.numpy(), mask)

    def observe(self, inputs, targets):
        if self.receipt._boundary < self.stop_step:
            if self.train_view is None:
                self.receipt.observe(inputs, targets)
            else:
                if self._prefetched is None:
                    raise ValueError("paid batch lacks its native CPU transfer staging digest")
                self.receipt.observe_staged(self._prefetched)
                self._prefetched = None

    def complete(self, step):
        if step <= self.stop_step:
            self.receipt.complete(step)

    def covers(self, step):
        return self.receipt.identity["start_step"] < step <= self.stop_step

    def seal(self, checkpoint_dir, step, *, checkpoint_save_error=None):
        if not self.covers(step):
            if checkpoint_save_error is not None:
                raise checkpoint_save_error
            return

        import torch.distributed as dist

        identity = self.receipt.identity
        stage, rank = identity["stage"], identity["rank"]
        world = self.receipt.layout.world_size
        if world > 1 and (not dist.is_initialized() or dist.get_rank() != rank or dist.get_world_size() != world):
            raise ValueError("consumed receipt rank does not match the training process group")

        def gather(local):
            if world == 1:
                return [local]
            outcomes = [None] * world
            dist.all_gather_object(outcomes, local)
            return outcomes

        def check_errors(errors):
            failures = [f"rank {i}: {error}" for i, error in enumerate(errors) if error is not None]
            if failures:
                raise ValueError("; ".join(failures))

        metadata_sha256 = None
        lookahead_digest = None
        if checkpoint_save_error is not None:
            error = f"checkpoint save for step {step} in {checkpoint_dir}: {checkpoint_save_error}"
        else:
            error = None
            try:
                if step != self.receipt._boundary or self.receipt._pending:
                    raise ValueError("checkpoint step is not the recorder's completed accumulation boundary")
                if self.train_view is None:
                    if _hash_json(_read_inputs(stage, self.names, self.mixture)) != identity["inputs_sha256"]:
                        raise ValueError("input descriptor changed since the consumed recorder was opened")
                else:
                    self.train_view.recheck_compact()
                    if self._prefetched is None:
                        raise ValueError("viewed consumed receipt must record the native prefetched batch")
                    lookahead_digest = self._prefetched
                if rank == 0:
                    if self.train_view is not None:
                        self.train_view.validation_paths(require_any=False)
                    _, info = _checkpoint(Path(checkpoint_dir) / f"meta_{step:06d}.json")
                    if not info["model_present"]:
                        raise ValueError("saved checkpoint model file is missing")
                    metadata_sha256 = info["meta_sha256"]
            except Exception as exc:
                error = f"consumed receipt binding for step {step}: {exc}"

        # Send rank zero's metadata pin with all ranks' save and validation results.
        # A failed save stops every rank before any receipt is written.
        outcomes = gather((error, metadata_sha256))
        check_errors(item[0] for item in outcomes)
        metadata_sha256 = outcomes[0][1]
        path = self.directory / f"consumed_{stage}_{step:06d}_rank{rank}.json"
        error = None
        try:
            artifact = self.receipt.artifact(checkpoint_meta_sha256=metadata_sha256,
                                            lookahead_batch_digest=lookahead_digest)
            with path.open("x", encoding="utf-8") as output:
                json.dump(artifact, output, indent=2, sort_keys=True, allow_nan=False)
                output.write("\n")
        except Exception as exc:
            error = f"writing consumed receipt {path}: {exc}"
        # Check every rank's write result before any trainer rank enters the next collective.
        check_errors(gather(error))


def open_consumed_writer(args, *, stage, rank, world_size, accumulation, start_step, resolved_mixture, train_view=None):
    """Opt in to exact rank-local X/Y capture before prefetch and seal after saves."""
    if not args.consumed_receipts:
        return None
    if not args.diagnostics_run_id or not args.diagnostics_run_id.strip():
        raise ValueError("--consumed-receipts requires --diagnostics-run-id")
    if type(args.consumed_max_steps) is not int or args.consumed_max_steps <= 0:
        raise ValueError("--consumed-max-steps must be a positive integer")
    if stage == "sft":
        from tasks.registry import mixture_sources

        names = mixture_sources(resolved_mixture)
    elif stage == "base":
        names = [name for name, _ in resolved_mixture]
    else:
        raise ValueError("only pretraining and SFT support consumed receipts")
    layout = Layout(args.max_seq_len, args.device_batch_size, world_size, accumulation)
    revision = source_revision()
    inputs = (_read_inputs(stage, names, resolved_mixture) if train_view is None else
              _read_inputs(stage, names, resolved_mixture, view=train_view))
    receipt = ConsumedReceipt(stage=stage, rank=rank, layout=layout, start_step=start_step,
                              run_id=args.diagnostics_run_id, source_revision=revision, inputs_sha256=_hash_json(inputs),
                              train_view=train_view.identity if train_view is not None else None)
    directory = Path(args.consumed_receipts)
    directory.mkdir(parents=True, exist_ok=True)
    return _ConsumedWriter(directory, receipt, start_step + args.consumed_max_steps, names, resolved_mixture, train_view)


def _sft_roster(mixture):
    from tasks.registry import TaskView, build_sft_mixture, mixture_sources

    aliases, sizes = [], []
    for part in mixture.split(","):
        part = part.strip()
        name, _, suffix = part.rpartition(":")
        try:
            weight = float(suffix)
        except ValueError:
            name, weight = part, 1.0
        name = name or part
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("SFT mixture weights must be finite and nonnegative")
        full = int(weight)
        if full:
            aliases.extend([name] * full)
            sizes.extend([None] * full)
        if weight > full:
            aliases.append(name)
            sizes.append(weight - full)
    dataset, _, description = build_sft_mixture(mixture)
    if len(aliases) != len(dataset.tasks) or any((fraction is not None) != isinstance(task, TaskView)
                                                 for fraction, task in zip(sizes, dataset.tasks)):
        raise ValueError("SFT roster component mapping differs from stock mixture")
    def identify(index):
        position = int(dataset.order[index])
        component = bisect_right(dataset.starts, position) - 1
        return aliases[component], position - int(dataset.starts[component])
    roster = [{"source": name, "rows": len(task), "fractional_weight": fraction}
              for name, task, fraction in zip(aliases, dataset.tasks, sizes, strict=True)]
    return dataset, mixture_sources(mixture), identify, {"nominal_occurrences": len(dataset), "components_in_order": roster,
                                        "order_seed": 42, "description": description}


def _run_exposure(args):
    import torch
    from nanochat.tokenizer import get_token_bytes, get_tokenizer

    stage = args.stage
    layout = Layout(args.seq_len, args.microbatch, args.world_size, args.accumulation)
    origin, resume, checkpoint = 0, None, None
    if stage == "base" and args.resume_meta:
        meta, checkpoint = _checkpoint(args.resume_meta)
        origin = checkpoint["step"]
        resume = meta["dataloader_state_dict"]
        if "by_rank" in resume:
            raise ValueError("--resume-meta supports only legacy best-fit checkpoints, not seeded or lossless PT")
    tokenizer = get_tokenizer()
    roster = None
    if stage == "base":
        from nanochat.dataset import load_mixture

        mixture = load_mixture(args.mixture)
        if any(not name or not math.isfinite(weight) or weight <= 0 for name, weight in mixture):
            raise ValueError("resolved PT mixture must be finite and positive")
        train_view = view_for_args(args, kind="pt", mixture=mixture)
        source_paths = train_view.pt_paths(layout.world_size) if train_view is not None else None
        inputs = _read_inputs(stage, [name for name, _ in mixture], mixture, view=train_view)
        if checkpoint is not None:
            layout_checks = _layout_check(meta, {"layout": asdict(layout), "stage": stage, "inputs": inputs})
            if any(check["matches"] is False for check in layout_checks.values()):
                raise ValueError("resume metadata disagrees with requested layout, stage, or mixture")
        def make(rank):
            return _pt_batches(tokenizer, mixture, layout, rank, resume, train_view=train_view, source_paths=source_paths)
        unknown = ["upstream original ID across duplicate physical rows or source aliases", "unfetched payload bytes"]
    else:
        if args.num_iterations != -1 and args.num_iterations <= 0:
            raise ValueError("--num-iterations must be -1 (stock uncapped) or a positive training cap")
        train_view = view_for_args(args, kind="sft", mixture=args.mixture)
        if train_view is None:
            dataset, aliases, identify, roster = _sft_roster(args.mixture)
        else:
            dataset = sft_train_view(train_view)
            aliases, identify = list(train_view.metadata["sources"]), dataset.identify
            roster = {key: train_view.metadata[key] for key in ("canonical_distinct", "canonical_occurrences",
                      "eligible_distinct", "eligible_occurrences", "order_seed", "whole_lane_max")}
            roster["sources"] = {alias: {k: v for k, v in source.items() if k not in ("rows", "validation_files")}
                                 for alias, source in train_view.metadata["sources"].items()}
        if len(dataset) < layout.world_size:
            raise ValueError("SFT roster is smaller than rank count; stock cursor would exceed the roster")
        inputs = _read_inputs(stage, aliases, args.mixture, view=train_view)
        token_bytes = get_token_bytes().tolist()
        if len(token_bytes) != tokenizer.get_vocab_size() or any(type(n) is not int or n < 0 for n in token_bytes):
            raise ValueError("token-byte map does not match tokenizer vocabulary")
        def make(rank):
            return _sft_batches(dataset, tokenizer, token_bytes, identify, layout, rank, args.num_iterations)
        unknown = ["independent complete-checked corpus IDs across aliases", "greedy output lengths or stop reasons"]
    try:
        stream = trace_batches(stage=stage, layout=layout, horizon=args.horizon, max_batches=args.max_batches,
                               rank_factory=make, milestones=args.milestone, start_batch=args.start_batch, origin_step=origin,
                               include_lookahead=train_view is not None)
    finally:
        if stage == "sft" and train_view is not None:
            dataset.close()
    if train_view is not None:
        train_view.recheck_compact()
    result = {"schema_version": 1, "tool": args.command, "run_id": args.run_id,
            "source_revision": source_revision(), "stage": stage, "scope": "measured emitted stock CPU loader prefix",
            "status": stream.pop("status"), "basis": "emitted", "layout": asdict(layout), "inputs": inputs,
            "inputs_sha256": _hash_json(inputs), "runtime": {"device": "cpu", "torch": str(torch.__version__)},
            "resume": {"basis": "stock_approximate", "checkpoint": checkpoint, "state": resume} if resume else None,
            "stock_sft_num_iterations": args.num_iterations if stage == "sft" else None,
            "roster": roster, "stream": stream, "horizons": stream["horizons"], "consumed_boundary": None,
            "identity_scope": ("canonical PT alias and train ordinal; cross-rank distinct counts not pooled"
                               if stage == "base" and train_view is not None else
                               "SFT source + source row index; PT source + file/index/row-group + rank-local row offset; "
                               "cross-rank distinct counts not pooled"),
            "not_observed": ["optimizer-consumed streams", "successful weight updates", "full horizons beyond measured prefix", *unknown]}
    if train_view is not None:
        if stage == "sft" and args.start_batch == 1:
            result["mini_sft_qualified_cap"] = sft_qualified_cap(result, ceiling=args.horizon)
        elif stage == "base":
            result["roster"] = {alias: {key: source[key] for key in ("parent_train_rows", "eligible_rows")}
                                for alias, source in train_view.metadata["sources"].items()}
    return result


def _run_replay(args):
    left, left_digest = _load_json_with_sha256(args.left)
    if Path(args.right) == Path(args.left):
        right, right_digest = left, left_digest
    else:
        right, right_digest = _load_json_with_sha256(args.right)
    resume = right.get("resume") or left.get("resume")
    approximate = bool(resume and resume.get("basis") == "stock_approximate")
    checkpoint, consumed, checks = None, None, None
    through_batch = None
    if args.checkpoint_meta:
        meta, checkpoint = _checkpoint(args.checkpoint_meta)
        checks = _layout_check(meta, right)
        checks["model_file"] = {"matches": checkpoint["model_present"]}
        if not approximate:
            required = checkpoint["step"] * right["layout"]["accumulation"]
            stream = right["stream"]
            available = stream["training_comparable_through_batch"]
            stop = stream["stock_sft_completed_loop_steps_inferred"]
            matches = False if stop is not None and checkpoint["step"] > stop else True if available >= required else None
            checks["checkpoint_horizon"] = {"required_batches_per_rank": required, "comparable_through_batch": available,
                                            "matches": matches}
        layout = Layout(**right["layout"])
        names = set(checkpoint["optimizer_shards_present"])
        wanted = {f"optim_{checkpoint['step']:06d}_rank{rank}.pt" for rank in range(layout.world_size)}
        checks["optimizer_shard_roster"] = {"matches": names == wanted, "missing": sorted(wanted - names), "extra": sorted(names - wanted),
                                            "scope": "presence only; optimizer tensor/state equality not observed"}
        if approximate:
            checks["resume_anchor"] = {"matches": resume["checkpoint"]["meta_sha256"] == checkpoint["meta_sha256"],
                                       "scope": "saved rank-zero cursor/counters; pending prefetched tensors, document buffer and exact RNG/scaler state not restored"}
        if args.consumed_receipt:
            if not checkpoint["model_present"]:
                raise ValueError("consumed replay requires the checkpoint model file")
            consumed = verify_consumed((_load_json(path) for path in args.consumed_receipt), right, checkpoint,
                                       checkpoint_user_config=meta.get("user_config"))
            if not approximate:
                through_batch = required
    elif args.consumed_receipt:
        raise ValueError("--consumed-receipt requires --checkpoint-meta")
    comparison = compare_streams(left, right, through_batch=through_batch)
    prefix_complete = through_batch is not None and _complete_prefix(comparison, through_batch, layout.world_size)
    lookahead = _compare_native_lookahead(left, right, through_batch)
    if lookahead is not None:
        comparison["native_lookahead"] = lookahead
    if through_batch is not None:
        comparison["checkpoint_bounded_through_batch"] = through_batch
    result = comparison["result"]
    differs = result == "mismatch" or lookahead is not None and lookahead["result"] == "mismatch"
    unexpected = ((args.expect == "match" and differs and not approximate)
                  or (args.expect == "difference" and result == "match" and not differs))
    if result == "incompatible_layout" or unexpected:
        status = "failed"
    elif checks and any(check["matches"] is False for check in checks.values()):
        status = "failed"
    elif result in ("no_overlap", "diagnostic_only"):
        status = "not_observed"
    elif (approximate or checks and (consumed is None or any(check["matches"] is None for check in checks.values()))
          or lookahead is not None and lookahead["result"] == "not_observed"
          or any(comparison["left_only_batches_per_rank"].values())
          or any(comparison["right_only_batches_per_rank"].values())
          or not prefix_complete and (left["status"] == "partial" or right["status"] == "partial")):
        status = "partial"
    else:
        status = "ok"
    revision = source_revision()
    fresh = bool(prefix_complete and not resume and consumed["start_step"] == 0
                 and revision is not None and left.get("source_revision") == right.get("source_revision") == revision
                 and consumed.get("run_id", right["run_id"]) == args.run_id and comparison.get("inputs_identical") is True
                 and (lookahead is None or lookahead["result"] == "match")
                 and all(check["matches"] is True for check in checks.values()))
    return {"schema_version": 1, "tool": "replay", "run_id": args.run_id, "source_revision": revision,
            "scope": "measured emitted stream comparison; optional consumed receipt verification", "status": status,
            "checkpoint": checkpoint, "checkpoint_layout": checks, "comparison": comparison,
            "artifacts": {"left_sha256": left_digest, "right_sha256": right_digest},
            "expected_comparison": args.expect,
            "consumed_boundary": consumed,
            "fresh_consumed_comparison": fresh,
            "resume_contract": "approximate stock PT cursor; matching sampled batches would not prove exact continuation" if approximate else None,
            "not_observed": ["weights/logit reload parity (use runtime)", "next optimizer update parity", "exact training continuation"]}


_SOURCE_ENDPOINT_COUNTS = (
    "placed_records", "cropped_records", "input_positions", "target_positions",
    "supervised_targets", "supervised_positive_byte_positions", "distinct_touched_locators",
    "distinct_complete_locators", "distinct_partial_locators",
)
_MASK_ENDPOINT_COUNTS = ("loss_valid_targets", "ignored_targets", "pad_target_positions")


def _endpoint_snapshot(artifact, step):
    """Sum counts by rank; distinct IDs are counted within each rank only."""
    layout = Layout(**artifact["layout"])
    stream = artifact["stream"]
    if (artifact.get("resume") or step <= 0 or stream.get("training_comparable_through_batch", 0) < step * layout.accumulation):
        return None
    rank_snapshots = [rank["horizons"].get(str(step)) for rank in stream["per_rank"].values()]
    if not all(snapshot is not None for snapshot in rank_snapshots):
        return None
    totals, sources, repeats = Counter(), defaultdict(Counter), defaultdict(Counter)
    for snapshot in rank_snapshots:
        expected = step * layout.seq_len * layout.microbatch * layout.accumulation
        if snapshot["padded_target_positions"] != expected or snapshot["padded_input_positions"] != expected:
            raise ValueError("exposure milestone positions do not match the checkpoint layout")
        totals["padded_positions"] += expected
        if artifact["stage"] == "sft":
            for k in _MASK_ENDPOINT_COUNTS:
                totals[k] += snapshot.get(k, 0)
        for source, row in snapshot["sources"].items():
            sources[source].update({k: row.get(k, 0) for k in _SOURCE_ENDPOINT_COUNTS})
            repeats[source].update({int(n): count for n, count in row["repeat_histogram"].items()})
    for source, counts in sources.items():
        histogram = repeats[source]
        if sum(n * count for n, count in histogram.items()) != counts["placed_records"]:
            raise ValueError("placement count does not reconcile with rank-local repeat histogram")
        counts["repeat_placements"] = sum((n - 1) * count for n, count in histogram.items())
    return {"totals": dict(totals), "sources": {source: {**counts, "repeat_histogram_rank_local": dict(sorted(repeats[source].items()))}
                                                for source, counts in sources.items()},
            "identity_scope": "additive sums of rank-local distinct counts and repeat histograms; not global distinct IDs"}


def _matched_arm(artifact, meta_path, receipt_paths):
    meta, checkpoint = _checkpoint(meta_path)
    if not checkpoint["model_present"]:
        raise ValueError("matched exposure requires both checkpoint model files")
    checks = _layout_check(meta, artifact)
    if any(check["matches"] is False for check in checks.values()):
        raise ValueError("checkpoint stage, mixture, source pins or layout disagree with the exposure trace")
    layout = Layout(**artifact["layout"])
    step = checkpoint["step"]
    terminal = meta["compute_ledger"]["stages"][-1]
    tokens = step * layout.positions_per_step
    flops = terminal.get("flops")
    if (step <= 0 or terminal.get("step") != step or terminal.get("tokens") != tokens
            or type(flops) not in (float, int) or not math.isfinite(flops) or flops <= 0):
        raise ValueError("checkpoint terminal stage must bind finite realized FLOPs and exact charged positions at its declared step")
    stop = artifact["stream"]["stock_sft_completed_loop_steps_inferred"]
    if stop is not None and step > stop:
        raise ValueError("checkpoint is beyond the observed stock SFT stopping boundary")
    consumed = (verify_consumed((_load_json(p) for p in receipt_paths), artifact, checkpoint,
                                checkpoint_user_config=meta.get("user_config"))
                if receipt_paths else None)
    snapshot = _endpoint_snapshot(artifact, step)
    exact = consumed is not None and consumed["start_step"] == 0
    tag = terminal.get("model_tag")
    stage = artifact["stage"]
    ident = (f"{stage}:{tag}:{step}" if isinstance(tag, str) and tag and
             not any(c.isspace() or c in ":/\\" for c in tag) else None)
    return {"checkpoint": {**checkpoint, "stage": stage, "tag": tag}, "checkpoint_id": ident,
            "source_revision": artifact["source_revision"], "inputs_sha256": artifact["inputs_sha256"],
            "layout": artifact["layout"], "checkpoint_layout_checks": checks,
            "layout_bound": all(c["matches"] is True for c in checks.values()),
            "charged_positions": tokens, "stage_flops": flops, "endpoint": snapshot,
            "endpoint_scope": ("not_observed" if snapshot is None else "matched_to_consumed_receipts" if exact
                               else "emitted_checkpoint_layout"), "consumed_boundary": consumed}


def _rate_delta(left_count, right_count, left_denominator, right_denominator):
    left = left_count / left_denominator if left_denominator else None
    right = right_count / right_denominator if right_denominator else None
    # Estimate how much the count would change if only the number of positions changed.
    expected = None if left is None else left * (right_denominator - left_denominator)
    change = right_count - left_count
    return {"left_count": left_count, "right_count": right_count, "left_rate": left, "right_rate": right,
            "rate_delta": right - left if left is not None and right is not None else None,
            "count_delta": change, "expected_count_delta_at_left_rate": expected,
            "count_delta_beyond_left_rate": change - expected if expected is not None else None}


def _endpoint_delta(left, right):
    if left is None or right is None:
        return None
    a, b = left["totals"]["padded_positions"], right["totals"]["padded_positions"]
    mask = {key: _rate_delta(left["totals"][key], right["totals"][key], a, b)
            for key in left["totals"].keys() & right["totals"].keys() if key in _MASK_ENDPOINT_COUNTS}
    sources = {}
    for name in sorted(left["sources"].keys() | right["sources"].keys()):
        l, r = left["sources"].get(name, {}), right["sources"].get(name, {})
        sources[name] = {
            "target_share": _rate_delta(l.get("target_positions", 0), r.get("target_positions", 0), a, b),
            "repeat_placement_share": _rate_delta(l.get("repeat_placements", 0), r.get("repeat_placements", 0),
                                                 l.get("placed_records", 0), r.get("placed_records", 0)),
            "rank_local_coverage_delta": {k: r.get(k, 0) - l.get(k, 0) for k in _SOURCE_ENDPOINT_COUNTS if k.startswith("distinct_")},
        }
    return {"padded_positions_delta": b - a, "sft_masks": mask, "sources": sources}


def _run_exposure_match(args):
    if not (0 <= args.flop_relative_tolerance < 1 and 0 < args.minimum_share_shift <= 1):
        raise ValueError("FLOP relative tolerance must be in [0, 1); minimum share shift must be in (0, 1]")
    left, left_hash = _load_json_with_sha256(args.left)
    right, right_hash = _load_json_with_sha256(args.right)
    if left["stage"] != right["stage"]:
        raise ValueError("exposure matching needs two endpoints of the same stage")
    l = _matched_arm(left, args.left_checkpoint_meta, args.left_consumed_receipt)
    r = _matched_arm(right, args.right_checkpoint_meta, args.right_consumed_receipt)
    common_step = min(l["checkpoint"]["step"], r["checkpoint"]["step"]) if l["layout"] == r["layout"] else None
    through_batch = None if common_step is None else common_step * l["layout"]["accumulation"]
    comparison = compare_streams(left, right, through_batch=through_batch)
    lookahead = _compare_native_lookahead(left, right, through_batch)
    if lookahead is not None:
        comparison["native_lookahead"] = lookahead
    common_complete = _complete_prefix(comparison, through_batch, l["layout"]["world_size"])
    exact = all(arm["endpoint_scope"] == "matched_to_consumed_receipts" and arm["layout_bound"] for arm in (l, r))
    common = {"completed_step": common_step, "complete": common_complete, "comparison": comparison,
              "scope": ("not_observed" if comparison["result"] in {"incompatible_layout", "no_overlap", "diagnostic_only"}
                        else "matched_to_consumed_receipts" if exact and common_complete else "emitted_tensors")}
    extensions = {}
    for name, artifact, arm in (("left", left, l), ("right", right, r)):
        if common_step is None:
            prefix_snapshot = None
        elif common_step == arm["checkpoint"]["step"]:
            prefix_snapshot = arm["endpoint"]
        else:
            prefix_snapshot = _endpoint_snapshot(artifact, common_step)
        extensions[name] = _endpoint_delta(prefix_snapshot, arm["endpoint"])
    delta = _endpoint_delta(l["endpoint"], r["endpoint"])
    shifts = {}
    if delta is not None:
        for name, source in delta["sources"].items():
            for metric in ("target_share", "repeat_placement_share"):
                change = source[metric]["rate_delta"]
                if change is not None and abs(change) >= args.minimum_share_shift:
                    shifts[f"{name}:{metric}"] = change
        for name, row in delta["sft_masks"].items():
            change = row["rate_delta"]
            if change is not None and abs(change) >= args.minimum_share_shift:
                shifts[name] = change
    gap = abs(l["stage_flops"] - r["stage_flops"]) / max(l["stage_flops"], r["stage_flops"])
    matched = gap <= args.flop_relative_tolerance
    recommendation = None
    if comparison["result"] == "mismatch" or lookahead is not None and lookahead["result"] == "mismatch":
        recommendation = ("localize_consumed_prefix_divergence" if common["scope"] == "matched_to_consumed_receipts"
                          else "localize_emitted_prefix_divergence")
    elif shifts and matched and l["charged_positions"] != r["charged_positions"] and comparison["inputs_identical"]:
        recommendation = ("matched_position_contrast" if exact and common_complete and comparison["result"] == "match"
                          else "verify_consumed_before_follow_up")
    return {"schema_version": 1, "tool": "exposure-match", "run_id": args.run_id, "source_revision": source_revision(),
            "scope": "checkpoint-bound stage FLOPs, measured emitted exposure, optional exact consumed digest receipts",
            "status": "ok" if exact and common_complete and delta is not None
            and (lookahead is None or lookahead["result"] != "not_observed") else "partial",
            "stage": left["stage"], "arms": {"left": l, "right": r},
            "endpoint_evidence_scope": "matched_to_consumed_receipts" if exact else "emitted_or_unobserved",
            "artifacts": {"left_sha256": left_hash, "right_sha256": right_hash},
            "matched_flops": {"left_flops": l["stage_flops"], "right_flops": r["stage_flops"],
                              "relative_gap": gap, "tolerance": args.flop_relative_tolerance, "within_tolerance": matched},
            "shared_prefix": common, "endpoint_delta": delta, "extensions_from_shared_prefix": extensions,
            "follow_up": {"recommendation": recommendation, "minimum_share_shift": args.minimum_share_shift, "observed_shifts": shifts,
                          "scope": "exposure contrast only; no performance effect or exact continuation is established"}}


def register(subparsers):
    for command, stage in (("exposure-pt", "base"), ("exposure-sft", "sft")):
        parser = subparsers.add_parser(command, help="Observe actual stock loader tensors and exposure")
        parser.add_argument("--mixture", required=True)
        add_view_arguments(parser)
        for field in ("seq-len", "microbatch", "world-size", "accumulation", "horizon"):
            parser.add_argument(f"--{field}", type=int, required=True)
        parser.add_argument("--milestone", type=int, action="append", default=[],
                            help="Additional relative completed-loop step to summarize; repeat to share a fresh viewed PT "
                                 "trace with shorter endpoints, including each milestone's native lookahead")
        parser.add_argument("--max-batches", type=int, default=8, help="Maximum actual microbatches per rank (default: 8)")
        parser.add_argument("--start-batch", type=int, default=1, help="Discard earlier per-batch digests, not earlier loader work")
        if stage == "base":
            parser.add_argument("--resume-meta", help="Start from a legacy best-fit checkpoint's approximate fetch cursor")
        else:
            parser.add_argument("--num-iterations", type=int, default=-1,
                                help="Actual SFT trainer stop cap, distinct from the observation horizon (-1 = one pass)")
        parser.set_defaults(handler=_run_exposure, command=command, stage=stage)
    parser = subparsers.add_parser("replay", help="Compare rank-aligned exposure digests and optionally validate a checkpoint boundary")
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    parser.add_argument("--checkpoint-meta", help="Explicit meta_STEP.json with sibling model and optimizer shards")
    parser.add_argument("--consumed-receipt", action="append", default=[], help="Rank-local exact receipt JSON; repeat for every rank")
    parser.add_argument("--expect", choices=("match", "difference", "either"), default="match")
    parser.set_defaults(handler=_run_replay)
    parser = subparsers.add_parser("exposure-match", help="Compare checkpoint-bound exposure endpoints, charges and shared prefix")
    for arm in ("left", "right"):
        parser.add_argument(f"--{arm}", required=True, help="Emitted exposure receipt for this arm")
        parser.add_argument(f"--{arm}-checkpoint-meta", required=True)
        parser.add_argument(f"--{arm}-consumed-receipt", action="append", default=[], help="Repeat for each rank")
    parser.add_argument("--flop-relative-tolerance", type=float, default=0.0, help="Descriptive stage FLOP gap tolerance (gap / max arm FLOPs); not a tensor match test")
    parser.add_argument("--minimum-share-shift", type=float, default=0.01, help="Material rate change for exposure follow-up")
    parser.set_defaults(handler=_run_exposure_match)
