"""Shared stock best-fit SFT batch generator, independent of training startup."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class SFTPackingState:
    last_step: bool = False
    approx_progress: float = 0.0
    current_epoch: int = 1


def sft_data_generator_bos_bestfit(
    split, dataset, tokenizer, *, seq_len, microbatch, rank, world_size,
    accumulation, num_iterations, device, state, buffer_size=100,
):
    """Pack whole rendered conversations and pad the row when none fits.

    Shift the targets and loss mask by one position relative to the inputs.
    """
    assert split in {"train", "val"}, "split must be 'train' or 'val'"
    dataset_size = len(dataset)
    assert dataset_size > 0
    row_capacity = seq_len + 1
    bos_token = tokenizer.get_bos_token_id()
    device = torch.device(device)
    use_cuda = device.type == "cuda"
    conv_buffer = []
    cursor = rank
    consumed = rank
    epoch = 1
    it = 0

    def refill_buffer():
        nonlocal cursor, epoch
        while len(conv_buffer) < buffer_size:
            conversation = dataset[cursor]
            ids, mask = tokenizer.render_conversation(conversation, max_tokens=row_capacity)
            conv_buffer.append((ids, mask))
            cursor += world_size
            if cursor >= dataset_size:
                cursor %= dataset_size
                epoch += 1

    while True:
        rows = []
        mask_rows = []
        for _ in range(microbatch):
            row = []
            mask_row = []
            while len(row) < row_capacity:
                refill_buffer()
                remaining = row_capacity - len(row)
                best_idx = -1
                best_len = 0
                for i, (conv, _) in enumerate(conv_buffer):
                    conv_len = len(conv)
                    if conv_len <= remaining and conv_len > best_len:
                        best_idx = i
                        best_len = conv_len
                if best_idx >= 0:
                    conv, conv_mask = conv_buffer.pop(best_idx)
                    row.extend(conv)
                    mask_row.extend(conv_mask)
                    consumed += world_size
                else:
                    row.extend([bos_token] * remaining)
                    mask_row.extend([0] * remaining)
                    break
            rows.append(row)
            mask_rows.append(mask_row)

        it += 1
        if 0 < num_iterations * accumulation <= it and split == "train":
            state.last_step = True
        if split == "train":
            state.current_epoch = epoch
            state.approx_progress = (it / (num_iterations * accumulation)
                                     if num_iterations > 0 else consumed / dataset_size)
            if consumed >= dataset_size:
                state.last_step = True

        batch_array = np.asarray(rows, dtype=np.int64)
        inputs = torch.empty((microbatch, seq_len), dtype=torch.int32, device="cpu", pin_memory=use_cuda)
        targets = torch.empty((microbatch, seq_len), dtype=torch.int64, device="cpu", pin_memory=use_cuda)
        np.copyto(inputs.numpy(), batch_array[:, :-1], casting="unsafe")
        target_array = targets.numpy()
        np.copyto(target_array, batch_array[:, 1:])
        # The first padding zero masks the target at the transition into padding.
        ignored = np.asarray(mask_rows, dtype=np.bool_)[:, 1:]
        np.logical_not(ignored, out=ignored)
        np.copyto(target_array, np.int64(-1), where=ignored)
        del target_array  # release the alias so pinned storage can be recycled after DMA
        if device.type != "cpu":
            inputs = inputs.to(device, non_blocking=use_cuda)
            targets = targets.to(device, non_blocking=use_cuda)
        yield inputs, targets
