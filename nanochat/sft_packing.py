"""
Best-fit packing of SFT conversations into rows of inputs and targets.

Each row starts with BOS and holds whole rendered conversations; when no buffered conversation
fits the rest of a row, the row is padded with BOS and those positions get no target (-1), so no
token is ever cropped away. Targets are the next tokens of the assistant replies only, as marked
by the tokenizer's loss mask. Used by scripts/chat_sft.py for the training stream (directly, or
through its exact-step stream) and for the validation loader.
"""

from dataclasses import dataclass
from itertools import islice

import numpy as np
import torch

from nanochat._packing import LengthBuckets


@dataclass
class SFTPackingState:
    """Progress shared by the training stream and the training loop."""
    last_step: bool = False
    approx_progress: float = 0.0
    current_epoch: int = 1


def sft_data_generator_bos_bestfit(
    split, dataset, tokenizer, *, seq_len, microbatch, rank, world_size,
    accumulation, num_iterations, device, state, buffer_size=100, stage_batch=None, finite=False,
):
    """Pack whole rendered conversations and pad the row when none fits.

    Shift the targets and loss mask by one position relative to the inputs.
    A finite training stream visits each rank's occurrences once and yields its
    final batch with padding if needed. Its caller decides which batches to train on.
    stage_batch observes (inputs, targets, mask=loss_mask) of each batch on the CPU.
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
    cursor = rank
    consumed = rank
    epoch = 1
    it = 0
    stop_batch = num_iterations * accumulation if num_iterations > 0 else 0

    def refill_buffer():
        """Render conversations of this rank into the buffer until it holds buffer_size."""
        nonlocal cursor, epoch
        while len(conv_buffer) < buffer_size and (not finite or cursor < dataset_size):
            entry = tokenizer.render_conversation(dataset[cursor], max_tokens=row_capacity)
            conv_buffer.append(len(entry[0]), entry)
            cursor += world_size
            if not finite and cursor >= dataset_size:
                cursor %= dataset_size
                epoch += 1

    while True:
        if finite and cursor >= dataset_size and not len(conv_buffer):
            return
        rows = []
        mask_rows = []
        for _ in range(microbatch):
            row = []
            mask_row = []
            while len(row) < row_capacity:
                refill_buffer()
                remaining = row_capacity - len(row)
                best = conv_buffer.pop_fit(remaining)
                if best is not None:
                    conv, conv_mask = best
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
        inputs = torch.empty((microbatch, seq_len), dtype=torch.int32, device="cpu",
                             pin_memory=use_cuda)
        targets = torch.empty((microbatch, seq_len), dtype=torch.int64, device="cpu",
                              pin_memory=use_cuda)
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
