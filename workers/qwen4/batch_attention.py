"""Qwen4 projections around standalone direct paged causal GQA."""

import torch

from continuous.paged_gqa import PagedGQA
from projections import output_projection, prompt_linear


class PromptLayout:
    """One causal mask and one live KV destination list per right-padded prefill."""

    def __init__(self, lengths, positions, slots, tables, block, offset=0, slot_ids=None):
        self.lengths = lengths
        self.slot_slice = None
        if slot_ids and slot_ids == list(range(slot_ids[0], slot_ids[0] + len(slot_ids))):
            self.slot_slice = slice(slot_ids[0], slot_ids[0] + len(slot_ids))
        self.width = width = max(lengths)
        step = positions[:width]
        context = torch.arange(offset + width, device=positions.device) if offset else step
        self.mask = context[None, :] <= step[:, None]
        self.history = tables.index_select(0, slots)[:, : offset // block].flatten() if offset else None
        if min(lengths) == width:
            self.rows = None
            pos = positions
            slot = slots[:, None].expand(-1, width).reshape(-1)
        else:
            self.rows = torch.cat([step[:n] - offset + i * width for i, n in enumerate(lengths)])
            pos = positions.index_select(0, self.rows)
            slot = slots.index_select(0, self.rows // width)
        self.physical = tables[slot, pos // block].long() * block + pos % block

    def attention(self, q, k, v, gate, keys, values):
        for bank, source in ((keys, k), (values, v)):
            live = source if self.rows is None else source.index_select(0, self.rows)
            bank.flatten(0, 1).index_copy_(0, self.physical, live)

        def heads(x, bank=None):
            rows = x.unflatten(0, (len(self.lengths), self.width))
            if bank is not None and self.history is not None:
                prefix = bank.index_select(0, self.history).view(len(rows), -1, *x.shape[1:])
                rows = torch.cat((prefix, rows), dim=1)
            return rows.transpose(1, 2)

        # Match the serial BF16 SDPA reduction. Right padding is always in the
        # future of a live query and is never committed to a physical KV page.
        out = torch.nn.functional.scaled_dot_product_attention(
            heads(q), heads(k, keys), heads(v, values), attn_mask=self.mask, enable_gqa=True
        )
        return out.transpose(1, 2).reshape_as(q) * gate.sigmoid()


class BatchAttention:
    """Independent per-slot paged KV state for Qwen4 dense causal attention."""

    def __init__(self, attn, num_pages, block_size):
        if (attn.h, attn.k, attn.d) != (16, 2, 256):
            raise ValueError("paged attention requires Qwen4 16:2 heads of width 256")
        if attn.keys.dtype != torch.bfloat16 or not attn.keys.is_cuda:
            raise ValueError("paged KV requires CUDA BF16 storage")
        context = min(2048, attn.budget, attn.c.context)
        self.attn = attn
        self.paged = PagedGQA(num_pages, block_size, attn.h, attn.k, attn.d, context, device=attn.keys.device)
        self.num_pages, self.block_size, self.max_context = num_pages, block_size, context
        self.keys, self.values = self.paged.keys, self.paged.values

    def clear(self, pages):
        self.paged.clear(pages)

    def save(self, physical):
        """Transfer this prompt from the serial worker's temporary dense cache."""
        for bank, source in ((self.keys, self.attn.keys), (self.values, self.attn.values)):
            bank.flatten(0, 1).index_copy_(0, physical, source[: len(physical)])

    def _sdpa(self, q, k, v, gate, mapping):
        physical, pages, mask = mapping
        n = len(q)

        def gather(bank, new):
            bank.flatten(0, 1).index_copy_(0, physical, new)
            rows = bank.index_select(0, pages).view(n, -1, self.attn.k, self.attn.d)
            return rows[:, : mask.size(-1)].transpose(1, 2)

        out = torch.nn.functional.scaled_dot_product_attention(
            q.unsqueeze(2),
            gather(self.keys, k),
            gather(self.values, v),
            attn_mask=mask[:, None, None, :],
            enable_gqa=True,
        )
        return out.squeeze(2) * gate.sigmoid()

    def _check(self, x, angles, positions, slots, tables, lengths):
        if x.ndim != 2 or x.dtype != torch.bfloat16 or x.device != self.keys.device:
            raise ValueError("x must be a CUDA BF16 matrix on the cache device")
        n = len(x)
        b, t, _ = self.paged._metadata(n, x.device, positions, slots, tables, lengths)
        if (
            not isinstance(angles, (tuple, list))
            or len(angles) != 2
            or any(
                a.shape != (n, 1, 32)
                or a.device != x.device
                or a.dtype not in (torch.bfloat16, torch.float32)
                or not a.is_contiguous()
                for a in angles
            )
            or angles[0].dtype != angles[1].dtype
        ):
            raise ValueError("angles must be matching contiguous CUDA [rows, 1, 32] tensors")
        return b, t

    def __call__(self, x, angles, positions, slots, tables, lengths=None, mapping=None):
        self._check(x, angles, positions, slots, tables, lengths)
        a, n = self.attn, len(x)
        qg, k, v = a._inputs(x, indexed=False)
        q, gate = qg.view(n, a.h, 2 * a.d).chunk(2, -1)
        # Multiple 128-token chunks must not trigger the single-sequence
        # bulk kernel simply because their combined row count reaches 512.
        prompt = isinstance(mapping, PromptLayout)
        q = a._rotate(q, a.gains[0], angles, bulk=not prompt)
        k = a._rotate(k.view(n, a.k, a.d), a.gains[1], angles, bulk=not prompt)
        v = v.view(n, 2, 256)
        if isinstance(mapping, PromptLayout):
            mixed = mapping.attention(q, k, v, gate, self.keys, self.values)
        elif mapping is None:
            mixed = self.paged(q, k, v, positions, slots, tables, lengths, gate=gate)
        else:
            mixed = self._sdpa(q, k, v, gate, mapping)
        if prompt and a.api.thor and a.fp8_out is None and n > 8 and min(mapping.lengths) <= 16:
            return prompt_linear(mixed.flatten(1), a.proj, mapping.lengths)
        return output_projection(a.api, mixed.flatten(1), a.proj, a.fp8_out)
