"""CPU ownership of exclusive physical KV pages and CUDA-graph padding slots."""

from collections import deque


class Slots:
    def __init__(self, capacity, context, block):
        if not (1 <= capacity <= 16 and context >= 2 and block > 0):
            raise ValueError("invalid batch geometry")
        self.block, self.context, self.capacity = block, context, capacity
        self.widths = [1 << i for i in range((capacity - 1).bit_length() + 1)]
        self.padding = max(0, self.widths[-1] // 2 - 1)
        self.stride = (context + block - 1) // block
        self.rows = [[] for _ in range(capacity)]
        self.cached = [0] * capacity
        self.free = deque(s * self.stride + i for i in range(self.stride) for s in range(capacity))
        self.num_pages = len(self.free) + self.padding

    def check(self, slots, values, *, new):
        if not slots or len(slots) != len(values) or len(set(slots)) != len(slots):
            raise ValueError("invalid batch or duplicate slot")
        for slot, value in zip(slots, values):
            if not 0 <= slot < self.capacity or not 0 < value < self.context:
                raise ValueError("slot or position out of range")
            if self.cached[slot] != (0 if new else value):
                raise ValueError("slot already active or noncontiguous decode")

    def extend(self, slot, end):
        pages = self.rows[slot]
        start = len(pages)
        needed = (end + self.block - 1) // self.block
        if not self.cached[slot] < end <= self.context or needed - start > len(self.free):
            raise ValueError("invalid KV append")
        pages.extend(self.free.popleft() for _ in range(needed - start))
        self.cached[slot] = end
        return start, pages[start:]

    def release(self, slot):
        pages, self.rows[slot] = self.rows[slot], []
        self.free.extend(pages)
        self.cached[slot] = 0
        return pages

    def padded(self, active):
        width = 1 << (len(active) - 1).bit_length()
        return active + list(range(self.capacity, self.capacity + width - len(active)))
