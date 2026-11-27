"""Shared stock best-fit SFT batch generator, independent of training startup."""

from dataclasses import dataclass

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
    """Pack whole rendered conversations, pad if none fits, and shift targets and mask."""
    assert split in {"train", "val"}, "split must be 'train' or 'val'"
    dataset_size = len(dataset)
    assert dataset_size > 0
    row_capacity = seq_len + 1
    bos_token = tokenizer.get_bos_token_id()
    use_cuda = torch.device(device).type == "cuda"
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
        row_lengths = []
        for _ in range(microbatch):
            row = []
            mask_row = []
            padded = False
            while len(row) < row_capacity:
                while len(conv_buffer) < buffer_size:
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
                    content_len = len(row)
                    row.extend([bos_token] * remaining)
                    mask_row.extend([0] * remaining)
                    padded = True
                    break
            row_lengths.append(content_len if padded else row_capacity)
            rows.append(row[:row_capacity])
            mask_rows.append(mask_row[:row_capacity])

        it += 1
        if 0 < num_iterations * accumulation <= it and split == "train":
            state.last_step = True
        if split == "train":
            state.current_epoch = epoch
            state.approx_progress = (it / (num_iterations * accumulation)
                                     if num_iterations > 0 else consumed / dataset_size)
            if consumed >= dataset_size:
                state.last_step = True

        batch_tensor = torch.tensor(rows, dtype=torch.long, pin_memory=use_cuda)
        inputs = batch_tensor[:, :-1].to(device=device, dtype=torch.int32, non_blocking=use_cuda).contiguous()
        targets = batch_tensor[:, 1:].to(device=device, dtype=torch.int64, non_blocking=use_cuda).contiguous()
        mask_tensor = torch.tensor(mask_rows, dtype=torch.int8)
        mask_targets = mask_tensor[:, 1:].to(device=device)
        targets[mask_targets == 0] = -1
        for i, content_len in enumerate(row_lengths):
            if content_len < row_capacity:
                targets[i, content_len-1:] = -1
        yield inputs, targets
