"""
Batches of conversations for SFT: nanochat's BOS-aligned best-fit packing with padding, and the
targets of the masked loss (assistant tokens only).

Used by scripts/chat_sft.py, for training and for its validation bpb (an endless stream that
restarts the data when it ends), and by scripts/evaluate_dev_loss.py (one pass: every
conversation of a set exactly once).

Packing:
   - Every row starts with BOS (the first token of every rendered conversation).
   - A buffer holds `buffer_size` rendered conversations. A row takes, again and again, the
     longest buffered conversation that fits entirely in what is left of it; when none fits, the
     rest of the row is padded with BOS, so no token is ever cropped.
   - A conversation longer than a row is truncated to the row when it is rendered
     (tokenizer.render_conversation(max_tokens=...)): it would never fit, and a buffer full of such
     conversations would only produce padding.
   - Ranks take every world_size-th conversation, starting at their rank.

Targets: inputs are a row without its last token, targets the row without its first token. A
target is -1 (ignore_index of the loss) where the rendered mask is 0 (user prompts, BOS, special
tokens, tool outputs) and on the padding.
"""

import torch


class ConversationPacker:
    """
    Packs the conversations of a dataset into rows of `row_capacity` tokens (see the module
    docstring). Iterating yields one micro-batch of `num_rows` rows at a time, as
    (rows, mask_rows, content_lengths). `consumed` counts the conversations placed in rows (with
    the rank's stride, as chat_sft's progress expects) and `epoch` the passes started over the data.
    The stream is endless, restarting the data when it ends; with one_pass=True it stops after the
    batch that places the last conversation, whose unused rows are pure padding.
    """

    def __init__(
        self,
        dataset,
        tokenizer,
        num_rows,
        row_capacity,
        rank=0,
        world_size=1,
        buffer_size=100,
        one_pass=False,
    ):
        """Store the settings and start with an empty buffer at the rank's first conversation."""
        assert len(dataset) > 0, "Cannot pack an empty dataset"
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.num_rows = num_rows
        self.row_capacity = row_capacity
        self.world_size = world_size
        self.buffer_size = buffer_size
        self.one_pass = one_pass
        self.bos_token = tokenizer.get_bos_token_id()
        self.buffer = []  # (token ids, loss mask) of rendered conversations
        self.cursor = rank  # next conversation to render
        self.consumed = rank  # conversations placed in rows, counted as chat_sft expects
        self.epoch = 1

    def data_left(self):
        """True while some conversation is buffered or still to be rendered."""
        return bool(self.buffer) or not self.one_pass or self.cursor < len(self.dataset)

    def refill(self):
        """Render conversations until the buffer is full (one pass: or until the data ends)."""
        while len(self.buffer) < self.buffer_size:
            if self.one_pass and self.cursor >= len(self.dataset):
                return
            conversation = self.dataset[self.cursor]
            # Truncated to a row: a longer conversation would never fit (see the module docstring)
            self.buffer.append(
                self.tokenizer.render_conversation(conversation, max_tokens=self.row_capacity)
            )
            self.cursor += self.world_size
            if self.cursor >= len(self.dataset) and not self.one_pass:
                self.cursor = self.cursor % len(self.dataset)
                self.epoch += 1

    def best_fit(self, remaining):
        """Index in the buffer of the longest conversation of at most `remaining` tokens, or -1."""
        best_index, best_length = -1, 0
        for index, (ids, _) in enumerate(self.buffer):
            if best_length < len(ids) <= remaining:
                best_index, best_length = index, len(ids)
        return best_index

    def next_row(self):
        """(row, mask_row, content length): whole conversations by best fit, then BOS padding."""
        row, mask_row = [], []
        while len(row) < self.row_capacity:
            self.refill()
            remaining = self.row_capacity - len(row)
            index = self.best_fit(remaining)
            if index < 0:
                content_length = len(row)
                row.extend([self.bos_token] * remaining)
                mask_row.extend([0] * remaining)
                return row, mask_row, content_length
            ids, mask = self.buffer.pop(index)
            row.extend(ids)
            mask_row.extend(mask)
            self.consumed += self.world_size
        return row, mask_row, self.row_capacity

    def __iter__(self):
        """Micro-batches (rows, mask_rows, content_lengths) while data is left."""
        while self.data_left():
            rows = [self.next_row() for _ in range(self.num_rows)]
            row_tokens, mask_rows, content_lengths = (list(column) for column in zip(*rows))
            yield row_tokens, mask_rows, content_lengths


def sft_batch(rows, mask_rows, content_lengths, device):
    """(inputs, targets) on `device` of packed rows: targets -1 off the assistant tokens."""
    row_capacity = len(rows[0])
    use_cuda = torch.device(device).type == "cuda"
    batch_tensor = torch.tensor(rows, dtype=torch.long, pin_memory=use_cuda)  # (B, T + 1)
    inputs = batch_tensor[:, :-1].to(device=device, dtype=torch.int32, non_blocking=use_cuda)
    inputs = inputs.contiguous()  # (B, T)
    targets = batch_tensor[:, 1:].to(device=device, dtype=torch.int64, non_blocking=use_cuda)
    targets = targets.contiguous()  # (B, T)

    # mask[1:] aligns with the targets (shifted by one)
    mask_tensor = torch.tensor(mask_rows, dtype=torch.int8)  # (B, T + 1)
    mask_targets = mask_tensor[:, 1:].to(device=device)  # (B, T)
    targets[mask_targets == 0] = -1

    # The padding of a row starts at its content length (a row of pure padding has none)
    for i, content_length in enumerate(content_lengths):
        if content_length < row_capacity:
            targets[i, max(content_length - 1, 0) :] = -1
    return inputs, targets
