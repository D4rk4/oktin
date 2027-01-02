"""Model-independent grouped prefill and graph-replayed one-step decoding.

One owner calls into a model callback. All positions, active rows, and logical
page tables are supplied explicitly. No model-specific imports or weights.
"""

import torch

if __package__:
    from .batch_slots import Slots
else:
    from batch_slots import Slots


class BatchRunner:
    def __init__(self, capacity, context, block, forward, clear, *, device, graphs=True):
        self.pool = Slots(capacity, context, block)
        self.forward = forward
        self.clear = clear
        self.device = torch.device(device)
        self.capture = graphs and self.device.type == "cuda"
        self.graphs = {}
        self.tables = torch.full(
            (capacity + self.pool.padding, self.pool.stride), -1, dtype=torch.int32, device=self.device
        )
        if self.pool.padding:
            self.tables[capacity:, 0] = torch.arange(
                capacity * self.pool.stride, self.pool.num_pages, device=self.device
            )

    def _long(self, values):
        return torch.tensor(values, dtype=torch.long, device=self.device)

    def _extend(self, slots, ends):
        for slot, end in zip(slots, ends, strict=True):
            start, pages = self.pool.extend(slot, end)
            if pages:
                self.tables[slot, start : start + len(pages)] = self._long(pages)

    def release(self, slot):
        if not 0 <= slot < self.pool.capacity:
            raise IndexError("invalid slot")
        pages = self.pool.rows[slot]
        if pages:
            self.clear(slot, self._long(pages))
            self.tables[slot, : len(pages)].fill_(-1)
            self.pool.release(slot)

    def _predict(self, ids, positions, slots, lengths):
        logits = self.forward(ids, positions, slots, self.tables, lengths)
        return logits.argmax(dim=-1)

    def prefill_logits(self, prompts, slots):
        """One forward for all incoming sequences, including ragged prompts."""
        lengths = [len(p) for p in prompts]
        self.pool.check(slots, lengths, new=True)
        width = max(lengths)
        self._extend(slots, lengths)
        ids = self._long([row + [0] * (width - len(row)) for row in prompts]).flatten()
        pos = torch.arange(width, device=self.device).repeat(len(slots))
        return self.forward(ids, pos, self._long(slots), self.tables, self._long(lengths))

    def prefill(self, prompts, slots):
        return self.prefill_logits(prompts, slots).argmax(dim=-1).tolist()

    def warmup(self):
        if not self.capture:
            return
        if any(self.pool.cached):
            raise RuntimeError("graph setup requires an idle runner")
        cap = self.pool.capacity
        self._extend(list(range(cap)), [1] * cap)
        try:
            for width in self.pool.widths:
                inputs = torch.zeros((3, width), dtype=torch.long, device=self.device)
                inputs[2] = torch.arange(width, device=self.device)
                for _ in range(2):
                    self._predict(*inputs.unbind(), None)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    logits = self.forward(*inputs.unbind(), self.tables, None)
                    result = logits.argmax(dim=-1)
                graph.replay()
                self.graphs[width] = (graph, inputs, result, logits)
            torch.cuda.synchronize()
        finally:
            for slot in range(cap):
                self.release(slot)

    def decode(self, tokens, positions, slots, *, logits=False):
        self.pool.check(slots, positions, new=False)
        if len(tokens) != len(slots):
            raise ValueError("one token required per active slot")
        self._extend(slots, [p + 1 for p in positions])
        n = len(slots)
        if not self.graphs:
            out = self.forward(
                self._long(tokens), self._long(positions), self._long(slots), self.tables, None
            )
            return out.float() if logits else out.argmax(dim=-1).tolist()
        padded = self.pool.padded(slots)
        graph, inputs, result, scores = self.graphs[len(padded)]
        tail = [0] * (len(padded) - n)
        host = torch.tensor([tokens + tail, positions + tail, padded], dtype=torch.long, device="cpu")
        inputs.copy_(host, non_blocking=True)
        graph.replay()
        return scores[:n].float().clone() if logits else result[:n].tolist()
