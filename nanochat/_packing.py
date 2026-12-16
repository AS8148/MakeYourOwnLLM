"""
Length buckets for best-fit packing: FIFO selection among entries of the same packing length.

Used by the best-fit pretraining loader (nanochat/dataloader.py) and the SFT packer
(nanochat/sft_packing.py): popping the largest entry that fits is a bisect, not a scan.
"""

from bisect import bisect_right, insort
from collections import deque


class LengthBuckets:
    """Sorted length-indexed FIFO queues supporting best-fit and shortest-entry pops."""

    __slots__ = ("_buckets", "_lengths", "_size")

    def __init__(self):
        self._buckets = {}
        self._lengths = []
        self._size = 0

    def __len__(self):
        return self._size

    def append(self, length, entry):
        """Add entry under its packing length, after the older entries of that length."""
        bucket = self._buckets.get(length)
        if bucket is None:
            insort(self._lengths, length)
            self._buckets[length] = deque((entry,))
        else:
            bucket.append(entry)
        self._size += 1

    def pop_fit(self, remaining):
        """Remove the oldest entry at the largest positive length that fits, or return None."""
        idx = bisect_right(self._lengths, remaining) - 1
        if idx >= 0 and self._lengths[idx] > 0:
            return self._pop(idx)
        return None

    def pop_shortest(self):
        """Remove the oldest entry at the smallest original length, even if overlong."""
        return self._pop(0)

    def _pop(self, idx):
        """Remove and return the oldest entry of the idx-th smallest length."""
        length = self._lengths[idx]
        bucket = self._buckets[length]
        entry = bucket.popleft()
        if not bucket:
            del self._buckets[length]
            self._lengths.pop(idx)
        self._size -= 1
        return entry
