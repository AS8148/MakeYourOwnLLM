"""Shared stock best-fit SFT batch generator, independent of training startup."""

from collections import OrderedDict
from dataclasses import dataclass
from itertools import islice
from sys import getsizeof

import numpy as np
import torch

from nanochat._packing import LengthBuckets


_RENDERED_CACHE_BYTES = 32 * 1024 * 1024
_RENDERED_CACHE_ENTRY_BYTES = getsizeof((None, 0)) + getsizeof(0)
_RENDERED_TOKEN_INT_BYTES = getsizeof(2**63 - 1)


@dataclass
class SFTPackingState:
    last_step: bool = False
    approx_progress: float = 0.0
    current_epoch: int = 1


def sft_data_generator_bos_bestfit(
    split, dataset, tokenizer, *, seq_len, microbatch, rank, world_size,
    accumulation, num_iterations, device, state, buffer_size=100, stage_batch=None,
    cache_rendered=True, finite=False, stage_placement=None, stage_span=None,
):
    """Pack whole rendered conversations and pad the row when none fits.

    Shift the targets and loss mask by one position relative to the inputs.
    Only immutable compact datasets provide physical identities for render reuse.
    Observers that record each render can turn reuse off.
    A finite training stream visits each rank's occurrences once and yields its
    final batch with padding if needed. Its caller decides which batches to pay.
    stage_placement observes (dataset index, charged inputs, assistant targets,
    truncated) for each placed conversation.
    stage_span observes (dataset index, batch row, rendered start, rendered end,
    truncated) in unshifted row coordinates, with the end exclusive.
    """
    assert split in {"train", "val"}, "split must be 'train' or 'val'"
    dataset_size = len(dataset)
    assert dataset_size > 0
    finite = finite and split == "train"
    row_capacity = seq_len + 1
    bos_token = tokenizer.get_bos_token_id()
    device = torch.device(device)
    use_cuda = device.type == "cuda"
    conv_buffer = LengthBuckets()
    observe_placement = stage_placement is not None or stage_span is not None
    render_key = (getattr(dataset, "render_cache_key", None)
                  if split == "train" and cache_rendered and not observe_placement else None)
    rendered = OrderedDict() if render_key is not None else None
    empty_cache_bytes = getsizeof(rendered)
    rendered_bytes = 0
    cursor = rank
    consumed = rank
    epoch = 1
    it = 0
    stop_batch = num_iterations * accumulation if num_iterations > 0 else 0

    def refill_buffer():
        nonlocal cursor, epoch, rendered_bytes
        while len(conv_buffer) < buffer_size and (not finite or cursor < dataset_size):
            key = render_key(cursor) if render_key is not None else None
            cached = rendered.get(key) if rendered is not None else None
            if cached is not None:
                entry, _ = cached
                rendered.move_to_end(key)
            elif observe_placement:
                ids, mask = tokenizer.render_conversation(dataset[cursor], max_tokens=None)
                truncated = len(ids) > row_capacity
                if truncated:
                    ids, mask = ids[:row_capacity], mask[:row_capacity]
                entry = ids, mask, cursor, truncated
            else:
                entry = tokenizer.render_conversation(dataset[cursor], max_tokens=row_capacity)
                if rendered is not None:
                    ids, mask = entry
                    # Account for containers, distinct token ints conservatively, and
                    # the LRU itself. The binary mask references shared 0/1 ints.
                    size = (getsizeof(key) + getsizeof(entry) + getsizeof(ids) + getsizeof(mask)
                            + len(ids) * _RENDERED_TOKEN_INT_BYTES + _RENDERED_CACHE_ENTRY_BYTES)
                    if empty_cache_bytes + size <= _RENDERED_CACHE_BYTES:
                        rendered[key] = (entry, size)
                        rendered_bytes += size
                        while rendered and rendered_bytes + getsizeof(rendered) > _RENDERED_CACHE_BYTES:
                            _, (_, dropped_size) = rendered.popitem(last=False)
                            rendered_bytes -= dropped_size
                        if not rendered:
                            rendered.clear()  # OrderedDict otherwise retains its backing tables
            # Hits still enqueue every occurrence in the original order.
            conv_buffer.append(len(entry[0]), entry)
            cursor += world_size
            if not finite and cursor >= dataset_size:
                cursor %= dataset_size
                epoch += 1

    try:
        while True:
            if finite and cursor >= dataset_size and not len(conv_buffer):
                return
            rows = []
            mask_rows = []
            for row_index in range(microbatch):
                row = []
                mask_row = []
                while len(row) < row_capacity:
                    refill_buffer()
                    remaining = row_capacity - len(row)
                    best = conv_buffer.pop_fit(remaining)
                    if best is not None:
                        if not observe_placement:
                            conv, conv_mask = best
                        else:
                            conv, conv_mask, index, truncated = best
                            start = len(row)
                            if stage_placement is not None:
                                stage_placement(index, min(len(conv), seq_len - start),
                                                sum(conv_mask) - (conv_mask[0] if start == 0 else 0), truncated)
                            if stage_span is not None:
                                stage_span(index, row_index, start, start + len(conv), truncated)
                        mask_row.extend(conv_mask if row else islice(conv_mask, 1, None))
                        row.extend(conv)
                        consumed += world_size
                    else:
                        row.extend([bos_token] * remaining)
                        mask_row.extend([0] * (row_capacity - 1 - len(mask_row)))
                        break
                rows.append(row)
                mask_rows.append(mask_row)

            it += 1
            if not finite and 0 < stop_batch <= it and split == "train":
                state.last_step = True
            if split == "train":
                state.current_epoch = epoch
                state.approx_progress = (it / (num_iterations * accumulation)
                                         if num_iterations > 0 else consumed / dataset_size)
                if not finite and consumed >= dataset_size:
                    state.last_step = True

            batch_array = np.asarray(rows, dtype=np.int64)
            inputs = torch.empty((microbatch, seq_len), dtype=torch.int32, device="cpu", pin_memory=use_cuda)
            targets = torch.empty((microbatch, seq_len), dtype=torch.int64, device="cpu", pin_memory=use_cuda)
            np.copyto(inputs.numpy(), batch_array[:, :-1], casting="unsafe")
            target_array = targets.numpy()
            target_array.fill(-1)
            # mask_rows already excludes each row's first token, the unscored BOS.
            loss_mask = np.asarray(mask_rows, dtype=np.bool_)
            np.copyto(target_array, batch_array[:, 1:], where=loss_mask)
            del target_array  # release the alias so pinned storage can be recycled after DMA
            if stage_batch is not None:
                stage_batch(inputs, targets, mask=loss_mask)
            if device.type != "cpu":
                inputs = inputs.to(device, non_blocking=use_cuda)
                targets = targets.to(device, non_blocking=use_cuda)
            yield inputs, targets
    finally:
        if rendered is not None:
            rendered.clear()
