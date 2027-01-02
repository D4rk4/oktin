"""Qwen4 binding for the generic paged worker. Support independent or grouped prompt processing."""

from attention import Delta
from continuous.batch_runner import BatchRunner
from batch_attention import BatchAttention, PromptLayout
from batch_recurrent import BatchDelta, BatchLexical
from prefill import prefill
from speculative import dense_limit
from weights import project
import torch


def prompt_groups(lengths):
    """Keep full GDN chunks together and preserve the <=8-row verification kernels."""
    for offset in range(0, max(lengths), 128):
        full, tails, tiny = [], [], []
        for i, length in enumerate(lengths):
            remaining = length - offset
            if remaining >= 128:
                full.append(i)
            elif remaining > 8:
                tails.append(i)
            elif remaining > 0:
                tiny.append(i)
        for group in (full, tails):
            if group:
                yield offset, group
        if tiny:
            count = 8 // max(lengths[i] - offset for i in tiny)
            for start in range(0, len(tiny), count):
                yield offset, tiny[start : start + count]


def _mix(mixer, x, lengths):
    # Thor's skinny FP8 HC kernel chooses its split-K plan by row count.
    if lengths is None or min(lengths) > 32 or len(x) <= 8 or len(lengths) == 1:
        return mixer(x)
    width = max(lengths)
    parts = [mixer(row[:n]) for row, n in zip(x.split(width), lengths, strict=True)]

    def join(rows):
        return torch.cat(
            [
                torch.nn.functional.pad(t, (0, 0) * (t.ndim - 1) + (0, width - n))
                for t, n in zip(rows, lengths, strict=True)
            ]
        )

    return tuple(join(group) for group in zip(*parts))


class BatchModel(BatchRunner):
    def __init__(self, model, capacity, graph, *, dense_context=None):
        m = self.model = model
        context = m.c.context if dense_context is None else dense_context
        if context > min(2048, m.c.indexer_budget):
            raise ValueError("paged Qwen4 requires the dense attention window (at most 2048)")
        super().__init__(
            capacity, context, 16, self._forward, self._release, device=m.embed.device, graphs=graph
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
        self.pool.check(slots, lengths, new=True)
        self._extend(slots, lengths)
        last = [None] * len(slots)
        for offset, group in prompt_groups(lengths):
            rows = [prompts[i][offset : offset + 128] for i in group]
            live = tuple(map(len, rows))
            width = max(live)
            ids = self._long([row + [0] * (width - len(row)) for row in rows]).flatten()
            pos = self.model.positions.ids[offset : offset + width].repeat(len(rows))
            slot_ids = [slots[i] for i in group]
            active = self._long(slot_ids)
            layout = PromptLayout(live, pos, active, self.tables, self.pool.block, offset, slot_ids)
            x = self._layers(ids, pos, active, self.tables, self._long(live), layout)
            for j, i in enumerate(group):
                if lengths[i] <= offset + width:
                    last[i] = x[j * width + live[j] - 1]
        # Thor uses a different head and final mixer above eight rows.
        scores = []
        for panel in torch.stack(last).split(8):
            mixed, _ = self.model.mixer(panel)
            scores.append(project(self.model.api, mixed, self.model.head))
        return scores[0] if len(scores) == 1 else torch.cat(scores)

    def _release(self, slot, pages):
        for layer in (*self.ple.values(), *self.delta.values()):
            layer.clear(slot)
        for layer in self.attn.values():
            layer.clear(pages)

    def _mapping(self, positions, slots, tables):
        return None

    def _forward(self, ids, positions, slots, tables, lengths):
        mapping = self._mapping(positions, slots, tables)
        x = self._layers(ids, positions, slots, tables, lengths, mapping)
        mixed, _ = self.model.mixer(x)
        return project(self.model.api, mixed, self.model.head)

    def _layers(self, ids, positions, slots, tables, lengths, mapping, *, indexed=None):
        m = self.model
        angles = m.positions.angles(positions)
        live = mapping.lengths if lengths is not None else None
        x = m.embed.index_select(0, ids)[:, None].expand(-1, m.c.hc_count, -1)
        for i, layer in enumerate(m.layers):
            if i in self.ple:
                x = self.ple[i](x, ids, slots, lengths)
            mix, scale = _mix(layer.a, x, live)
            if i in self.delta:
                block = self.delta[i](mix, slots, lengths, layout=mapping if live is not None else None)
            elif indexed is not None:
                # The dense, recurrent and expert projections share the token batch.
                # Each QSA query must select from its own compressed history.
                workers, limits = indexed
                blocks = []
                for j, (worker, limit) in enumerate(zip(workers, limits, strict=True)):
                    row = slice(j, j + 1)
                    rope = tuple(a[row] for a in angles)
                    if worker is None:
                        y = self.attn[i](mix[row], rope, positions[row], slots[row], self.tables)
                    else:
                        y = worker.layers[i].attn(mix[row], positions[row], rope, limit, True)
                    blocks.append(y)
                block = torch.cat(blocks)
            else:
                block = self.attn[i](mix, angles, positions, slots, tables, lengths, mapping)
            x = layer.a.combine(x, block, scale)
            mix, scale = _mix(layer.b, x, live)
            if getattr(layer.mlp, "defer_shared", False):
                x = layer.mlp(mix, hc=(x, scale))
            elif live is not None and len(live) > 1 and getattr(layer.mlp, "split_router", False):
                x = layer.b.combine(x, layer.mlp(mix, prompt_lengths=mapping.lengths), scale)
            else:
                x = layer.b.combine(x, layer.mlp(mix), scale)
        return x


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
