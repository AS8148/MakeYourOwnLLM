"""Unit tests for `nanochat.loss_eval.evaluate_bpb` masked and unmasked BPB math."""

import math
import unittest

import torch

from nanochat.loss_eval import evaluate_bpb


class PositionLoss:
    """A stand-in model whose per-position loss is its input."""

    def get_device(self):
        return torch.device("cpu")

    def __call__(self, x, y, *, loss_reduction):
        return x


class BitsPerByteTests(unittest.TestCase):
    def test_ignores_masked_positions_and_zero_byte_tokens(self):
        lengths = torch.tensor([0, 2, 5], dtype=torch.int32)
        losses = torch.tensor([[64.0, 2.0, 4.0, 128.0]])
        cases = (
            (False, [0, 1, 2, 0], 6, 7),
            (True, [-1, 1, 2, 0], 6, 7),
            (None, [-20, 1, 2, 0], 6, 7),
        )
        for masked, ids, nats, size in cases:
            with self.subTest(masked=masked):
                batch = losses, torch.tensor([ids])
                bpb = evaluate_bpb(PositionLoss(), [batch], 1, lengths, masked_targets=masked)
                self.assertEqual(bpb, nats / (math.log(2) * size))

    def test_bpb_is_infinite_when_no_target_has_bytes(self):
        lengths = torch.tensor([0, 2])
        batch = torch.tensor([[5.0, 9.0]]), torch.tensor([[-1, 0]])
        bpb = evaluate_bpb(PositionLoss(), [batch], 1, lengths, masked_targets=True)
        self.assertEqual(bpb, math.inf)
