"""Qwen4 binding for the generic paged worker. Support independent or grouped prompt processing."""

from attention import Delta
from continuous.batch_runner import BatchRunner
from batch_attention import BatchAttention, PromptLayout
from batch_recurrent import BatchDelta, BatchLexical
from prefill import prefill
from speculative import dense_limit
from weights import project
import torch


class BatchModel(BatchRunner):
    def __init__(self, model, capacity, graph):
        m = self.model = model
        if m.c.context > min(2048, m.c.indexer_budget):
            raise ValueError("paged Qwen4 requires the dense attention window (at most 2048)")
        super().__init__(
            capacity, m.c.context, 16, self._forward, self._release, device=m.embed.device, graphs=graph
        )
        rows = capacity + self.pool.padding
        self.ple, self.delta, self.attn = {}, {}, {}
        for i, layer in enumerate(m.layers):
            if layer.ple:
                self.ple[i] = BatchLexical(layer.ple, rows)
            if isinstance(layer.attn, Delta):
                self.delta[i] = BatchDelta(layer.attn, rows)
            else:
                self.attn[i] = BatchAttention(layer.attn, self.pool.num_pages, self.pool.block)

    def _serial_logits(self, prompts, slots):
        lengths = [len(row) for row in prompts]
        self.pool.check(slots, lengths, new=True)
        self._extend(slots, lengths)
        scores = []
        for prompt, slot in zip(prompts, slots, strict=True):
            logits, _ = prefill(self.model, prompt, 128, False)
            scores.append(logits)
            for layer in (*self.ple.values(), *self.delta.values()):
                layer.save(slot)
            pos = self.model.positions.ids[: len(prompt)]
            pages = self.tables[slot].index_select(0, pos // self.pool.block).long()
            physical = pages * self.pool.block + pos % self.pool.block
            for layer in self.attn.values():
                layer.save(physical)
        return torch.stack(scores)

    def prefill_logits(self, prompts, slots):
        lengths = tuple(map(len, prompts))
        # Thor's dense serial path changes GDN algorithms at a full chunk.
        # Keep short prompts together even when another request needs chunking.
        if self.model.api.thor and any(n >= 128 for n in lengths):
            self.pool.check(slots, lengths, new=True)
            result = [None] * len(slots)
            for long, fn in ((False, self._grouped_logits), (True, self._serial_logits)):
                indices = [i for i, n in enumerate(lengths) if (n >= 128) == long]
                if indices:
                    scores = fn([prompts[i] for i in indices], [slots[i] for i in indices])
                    for i, score in zip(indices, scores, strict=True):
                        result[i] = score
            return torch.stack(result)
        return self._grouped_logits(prompts, slots)

    def _grouped_logits(self, prompts, slots):
        # The single model owner already has these lengths on the CPU. Keep
        # them through the callback to avoid a device sync for every layer.
        self._prompt_lengths = tuple(map(len, prompts))
        try:
            return super().prefill_logits(prompts, slots)
        finally:
            self._prompt_lengths = None

    def _release(self, slot, pages):
        for layer in (*self.ple.values(), *self.delta.values()):
            layer.clear(slot)
        for layer in self.attn.values():
            layer.clear(pages)

    def _mapping(self, positions, slots, tables):
        return None

    def _forward(self, ids, positions, slots, tables, lengths):
        m = self.model
        angles = m.positions.angles(positions)
        if lengths is not None:
            mapping = PromptLayout(self._prompt_lengths, positions, slots, tables, self.pool.block)
        else:
            mapping = self._mapping(positions, slots, tables)
        x = m.embed.index_select(0, ids)[:, None].expand(-1, m.c.hc_count, -1)
        for i, layer in enumerate(m.layers):
            if i in self.ple:
                x = self.ple[i](x, ids, slots, lengths)
            mix, scale = layer.a(x)
            if i in self.delta:
                block = self.delta[i](mix, slots, lengths)
            else:
                block = self.attn[i](mix, angles, positions, slots, tables, lengths, mapping)
            x = layer.a.combine(x, block, scale)
            mix, scale = layer.b(x)
            if getattr(layer.mlp, "defer_shared", False):
                x = layer.mlp(mix, hc=(x, scale))
            elif lengths is not None and getattr(layer.mlp, "split_router", False):
                x = layer.b.combine(x, layer.mlp(mix, prompt_lengths=mapping.lengths), scale)
            else:
                x = layer.b.combine(x, layer.mlp(mix), scale)
        if lengths is not None:
            rows = torch.arange(len(slots), device=x.device) * (len(ids) // len(slots)) + lengths - 1
            x = x.index_select(0, rows)
        mixed, _ = m.mixer(x)
        return project(m.api, mixed, m.head)


class SerialPrefillBatch(BatchModel):
    """Preserve the AGX1 prefill and SDPA buckets while sharing #149 slot ownership."""

    def __init__(self, model, capacity, graph):
        super().__init__(model, capacity, graph)
        self.span = min(512, self.pool.context)

    def prefill_logits(self, prompts, slots):
        return self._serial_logits(prompts, slots)

    def _mapping(self, positions, slots, tables):
        block = self.pool.block
        rows = tables.index_select(0, slots)[:, : (self.span + block - 1) // block]
        # Masked, unallocated pages must still point into the same slot.
        pages = torch.where(rows < 0, rows[:, :1], rows)
        current = pages.gather(1, (positions // block)[:, None]).flatten().long()
        physical = current * block + positions % block
        mask = self.model.positions.ids[: self.span] <= positions[:, None]
        return physical, pages.flatten(), mask

    def decode(self, tokens, positions, slots, *, logits=False):
        span = dense_limit(max(positions, default=0) + 1, self.pool.context)
        if span == self.span:
            return super().decode(tokens, positions, slots, logits=logits)
        # Captured graphs use the first bucket. Longer histories run eagerly.
        graphs, old_span = self.graphs, self.span
        try:
            self.graphs, self.span = {}, span
            return super().decode(tokens, positions, slots, logits=logits)
        finally:
            self.graphs, self.span = graphs, old_span
