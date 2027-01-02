"""Direct causal paged grouped-query BF16 attention on CUDA.

Inputs are sequence-major Q/K/V rows with one independent slot per sequence.
Callers own the page tables and must give active sequences private pages with
initialized causal prefixes and unique valid positions. No dense history is
materialized. Device metadata stays on the current stream for graph replay.
Invalid active slots, positions, lengths or physical page IDs yield NaNs rather
than an out-of-bounds read. Padded prefill rows neither write KV nor contribute.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _write_pages(K, V, Positions, Slots, Tables, Lengths, Keys, Values,
                 T: tl.constexpr, PAGE: tl.constexpr, TABLE_PAGES: tl.constexpr,
                 SLOTS: tl.constexpr, NUM_PAGES: tl.constexpr, CONTEXT: tl.constexpr,
                 KV_HEADS: tl.constexpr, D: tl.constexpr,
                 K_ROW: tl.constexpr, K_HEAD: tl.constexpr,
                 V_ROW: tl.constexpr, V_HEAD: tl.constexpr, HAS_LENGTHS: tl.constexpr):
    row = tl.program_id(0)
    kv = tl.program_id(1)
    seq = row // T
    within = row % T
    pos64 = tl.load(Positions + row)
    slot64 = tl.load(Slots + seq)
    length = tl.load(Lengths + seq) if HAS_LENGTHS else 1
    live = ((within < length) & (length >= 0) & (length <= T)
            & (slot64 >= 0) & (slot64 < SLOTS) & (pos64 >= 0) & (pos64 < CONTEXT))
    pos, slot = pos64.to(tl.int32), slot64.to(tl.int32)
    page = tl.load(Tables + slot * TABLE_PAGES + pos // PAGE, mask=live, other=-1)
    live = live & (page >= 0) & (page < NUM_PAGES)
    dim = tl.arange(0, D)
    dst = ((tl.where(live, page, 0) * PAGE + pos % PAGE) * KV_HEADS + kv) * D + dim
    key = tl.load(K + row * K_ROW + kv * K_HEAD + dim)
    value = tl.load(V + row * V_ROW + kv * V_HEAD + dim)
    tl.store(Keys + dst, key, mask=live)
    tl.store(Values + dst, value, mask=live)


@triton.jit
def _decode_parts(Q, Positions, Slots, Tables, Keys, Values, Partial, Stats,
                  PAGE: tl.constexpr, TABLE_PAGES: tl.constexpr, SLOTS: tl.constexpr,
                  NUM_PAGES: tl.constexpr, CONTEXT: tl.constexpr,
                  HEADS: tl.constexpr, KV_HEADS: tl.constexpr, GROUP: tl.constexpr,
                  D: tl.constexpr, Q_ROW: tl.constexpr, Q_HEAD: tl.constexpr,
                  SCALE: tl.constexpr, SPLITS: tl.constexpr, TILE: tl.constexpr):
    seq = tl.program_id(0)
    kv = tl.program_id(1)
    split = tl.program_id(2)
    h = tl.arange(0, 8)
    d = tl.arange(0, D)
    q = tl.load(Q + seq * Q_ROW + (kv * GROUP + h[:, None]) * Q_HEAD + d[None, :],
                mask=(h < GROUP)[:, None], other=0.)
    pos64 = tl.load(Positions + seq)
    slot64 = tl.load(Slots + seq)
    valid = (slot64 >= 0) & (slot64 < SLOTS) & (pos64 >= 0) & (pos64 < CONTEXT)
    pos, slot = pos64.to(tl.int32), slot64.to(tl.int32)
    end = tl.where(valid, pos + 1, 0)
    tiles = tl.cdiv(end, SPLITS * TILE)
    start = split * tiles * TILE
    high = tl.full((8,), -1.e20, tl.float32)
    total = tl.zeros((8,), tl.float32)
    acc = tl.zeros((8, D), tl.float32)
    bad = ~valid
    for step in range(tiles):
        col = start + step * TILE + tl.arange(0, TILE)
        live = col < end
        page = tl.load(Tables + slot * TABLE_PAGES + col // PAGE, mask=valid & live, other=-1)
        page_valid = (page >= 0) & (page < NUM_PAGES)
        bad = bad | (tl.sum((live & ~page_valid).to(tl.int32), 0) > 0)
        addr = ((tl.where(page_valid, page, 0)[:, None] * PAGE + (col % PAGE)[:, None]) * KV_HEADS + kv) * D + d[None, :]
        key = tl.load(Keys + addr, mask=(live & page_valid)[:, None], other=0.)
        value = tl.load(Values + addr, mask=(live & page_valid)[:, None], other=0.)
        score = tl.dot(q, tl.trans(key)) * SCALE
        active = (live & page_valid)[None, :]
        score = tl.where(active, score, -1.e20)
        peak = tl.maximum(high, tl.max(score, 1))
        correction = tl.exp2(high - peak)
        weight = tl.where(active, tl.exp2(score - peak[:, None]), 0.)
        acc = tl.dot(weight.to(tl.bfloat16), value, acc * correction[:, None])
        total = total * correction + tl.sum(weight, 1)
        high = peak
    base = (((seq * KV_HEADS + kv) * SPLITS + split) * 8 + h)
    tl.store(Partial + base[:, None] * D + d[None, :], acc)
    tl.store(Stats + base * 3, high)
    tl.store(Stats + base * 3 + 1, total)
    tl.store(Stats + base * 3 + 2, bad.to(tl.float32))


@triton.jit
def _decode_finish(Partial, Stats, Gate, Out, GATE_ROW: tl.constexpr,
                   GATE_HEAD: tl.constexpr, HEADS: tl.constexpr, KV_HEADS: tl.constexpr,
                   GROUP: tl.constexpr, D: tl.constexpr, HAS_GATE: tl.constexpr,
                   SPLITS: tl.constexpr):
    seq = tl.program_id(0)
    kv = tl.program_id(1)
    split = tl.arange(0, SPLITS)
    h = tl.arange(0, 8)
    d = tl.arange(0, D)
    base = ((seq * KV_HEADS + kv) * SPLITS + split[:, None]) * 8 + h[None, :]
    high = tl.load(Stats + base * 3)
    total = tl.load(Stats + base * 3 + 1)
    bad = tl.load(Stats + base * 3 + 2)
    peak = tl.max(high, 0)
    factor = tl.exp2(high - peak[None, :])
    denom = tl.sum(total * factor, 0)
    values = tl.load(Partial + base[:, :, None] * D + d[None, None, :])
    out = tl.sum(values * factor[:, :, None], 0) / tl.maximum(denom[:, None], 1.e-20)
    valid = (tl.sum(bad, 0) == 0) & (denom > 0.)
    result = out.to(tl.bfloat16).to(tl.float32)
    if HAS_GATE:
        gate = tl.load(Gate + seq * GATE_ROW + (kv * GROUP + h[:, None]) * GATE_HEAD + d[None, :],
                       mask=(h < GROUP)[:, None], other=0.)
        result *= tl.sigmoid(gate.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    result = tl.where(valid[:, None], result, float('nan'))
    tl.store(Out + (seq * HEADS + kv * GROUP + h[:, None]) * D + d[None, :], result,
             mask=(h < GROUP)[:, None])


@triton.jit
def _prefill(Q, Gate, Positions, Slots, Tables, Lengths, Keys, Values, Out,
             T: tl.constexpr, PAGE: tl.constexpr, TABLE_PAGES: tl.constexpr,
             SLOTS: tl.constexpr, NUM_PAGES: tl.constexpr, CONTEXT: tl.constexpr,
             HEADS: tl.constexpr, KV_HEADS: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr,
             Q_ROW: tl.constexpr, Q_HEAD: tl.constexpr, SCALE: tl.constexpr,
             GATE_ROW: tl.constexpr, GATE_HEAD: tl.constexpr, HAS_GATE: tl.constexpr,
             TILE: tl.constexpr):
    seq = tl.program_id(0)
    kv = tl.program_id(1)
    within = tl.program_id(2) * 2 + tl.arange(0, 16) // 8
    h = tl.arange(0, 16) % 8
    d = tl.arange(0, D)
    row = seq * T + within
    length = tl.load(Lengths + seq)
    slot64 = tl.load(Slots + seq)
    length_ok = (length >= 0) & (length <= T)
    exists = (within < T) & (h < GROUP) & ((within < length) | ~length_ok)
    pos64 = tl.load(Positions + row, mask=within < T, other=-1)
    slot_ok = (slot64 >= 0) & (slot64 < SLOTS)
    valid = exists & length_ok & slot_ok & (pos64 >= 0) & (pos64 < CONTEXT)
    pos, slot = pos64.to(tl.int32), slot64.to(tl.int32)
    qaddr = row[:, None] * Q_ROW + (kv * GROUP + h[:, None]) * Q_HEAD + d[None, :]
    query = tl.load(Q + qaddr, mask=valid[:, None], other=0.)
    end = tl.max(tl.where(valid, pos + 1, 0), 0)
    high = tl.full((16,), -1.e20, tl.float32)
    total = tl.zeros((16,), tl.float32)
    acc = tl.zeros((16, D), tl.float32)
    bad = exists & ~valid
    for start in range(0, end, TILE):
        col = start + tl.arange(0, TILE)
        in_range = col < end
        page = tl.load(Tables + slot * TABLE_PAGES + col // PAGE,
                       mask=in_range & slot_ok, other=-1)
        page_valid = (page >= 0) & (page < NUM_PAGES)
        causal = valid[:, None] & (col[None, :] <= pos[:, None])
        bad = bad | (tl.sum((causal & ~page_valid[None, :]).to(tl.int32), 1) > 0)
        addr = ((tl.where(page_valid, page, 0)[:, None] * PAGE + (col % PAGE)[:, None]) * KV_HEADS + kv) * D + d[None, :]
        key = tl.load(Keys + addr, mask=(in_range & page_valid)[:, None], other=0.)
        value = tl.load(Values + addr, mask=(in_range & page_valid)[:, None], other=0.)
        score = tl.dot(query, tl.trans(key)) * SCALE
        active = causal & page_valid[None, :]
        score = tl.where(active, score, -1.e20)
        peak = tl.maximum(high, tl.max(score, 1))
        correction = tl.exp2(high - peak)
        weight = tl.where(active, tl.exp2(score - peak[:, None]), 0.)
        acc = tl.dot(weight.to(tl.bfloat16), value, acc * correction[:, None])
        total = total * correction + tl.sum(weight, 1)
        high = peak
    out = (acc / tl.maximum(total[:, None], 1.e-20)).to(tl.bfloat16).to(tl.float32)
    if HAS_GATE:
        gate = tl.load(Gate + row[:, None] * GATE_ROW + (kv * GROUP + h[:, None]) * GATE_HEAD + d[None, :],
                       mask=exists[:, None], other=0.)
        out *= tl.sigmoid(gate.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    out = tl.where((valid & ~bad)[:, None], out, float('nan'))
    out = tl.where(exists[:, None], out, 0.)
    dst = (row[:, None] * HEADS + kv * GROUP + h[:, None]) * D + d[None, :]
    tl.store(Out + dst, out, mask=((within < T) & (h < GROUP))[:, None])


class PagedGQA:
    """Direct paged causal GQA with BF16 KV pages and graph-safe metadata.

    ``q`` is ``[B*T, Hq, D]``; ``k``/``v`` are ``[B*T, Hkv, D]``.
    Decode uses ``T=1`` and no lengths; grouped prefill uses one device int64
    length per sequence. ``slots`` indexes rows of the int32 page table.
    Optional ``gate`` fuses a BF16 sigmoid/multiply after BF16 attention.
    Query-to-KV head ratio must be 1..8 and D must be 64, 128, or 256.
    """

    def __init__(self, num_pages, block_size, num_query_heads, num_kv_heads,
                 head_dim, max_context, *, device="cuda"):
        dims = (num_pages, block_size, num_query_heads, num_kv_heads, head_dim, max_context)
        if any(not isinstance(value, int) or value < 1 for value in dims):
            raise ValueError("page, context and attention dimensions must be positive integers")
        if num_query_heads % num_kv_heads or num_query_heads // num_kv_heads > 8:
            raise ValueError("query heads must be a multiple of KV heads with ratio at most 8")
        if head_dim not in (64, 128, 256):
            raise ValueError("head_dim must be 64, 128, or 256")
        if num_pages * block_size * num_kv_heads * head_dim > 2**31 - 1:
            raise ValueError("paged KV storage exceeds the supported index range")
        if torch.device(device).type != "cuda":
            raise ValueError("paged attention requires a CUDA device")
        self.num_pages, self.block_size = num_pages, block_size
        self.num_query_heads, self.num_kv_heads = num_query_heads, num_kv_heads
        self.head_dim, self.max_context = head_dim, max_context
        self.group = num_query_heads // num_kv_heads
        self.keys = torch.zeros((num_pages, block_size, num_kv_heads, head_dim),
                                dtype=torch.bfloat16, device=device)
        self.values = torch.zeros_like(self.keys)

    def clear(self, pages):
        if pages.ndim != 1 or pages.dtype != torch.long or pages.device != self.keys.device or not pages.is_contiguous():
            raise ValueError("pages must be a contiguous CUDA int64 vector")
        self.keys.index_fill_(0, pages, 0)
        self.values.index_fill_(0, pages, 0)

    @staticmethod
    def _check_slots(slots, device):
        if (slots.ndim != 1 or slots.dtype != torch.long or slots.device != device
                or not slots.is_contiguous() or len(slots) == 0):
            raise ValueError("slots must be a nonempty contiguous CUDA int64 vector")
        return len(slots)

    @staticmethod
    def _check_positions(positions, n, device):
        if (positions.shape != (n,) or positions.dtype != torch.long
                or positions.device != device or not positions.is_contiguous()):
            raise ValueError("positions must be a contiguous CUDA int64 row vector")

    def _check_tables(self, tables, device):
        if (tables.ndim != 2 or tables.dtype != torch.int32 or tables.device != device
                or not tables.is_contiguous() or not tables.size(0) or not tables.size(1)):
            raise ValueError("tables must be a nonempty contiguous CUDA int32 matrix")
        if tables.size(1) > triton.cdiv(self.max_context, self.block_size):
            raise ValueError("page table exceeds the supported dense context")
        return min(self.max_context, tables.size(1) * self.block_size)

    @staticmethod
    def _check_lengths(lengths, b, t, device):
        if lengths is None:
            if t != 1:
                raise ValueError("prefill requires one valid length per sequence")
        elif (lengths.shape != (b,) or lengths.dtype != torch.long
              or lengths.device != device or not lengths.is_contiguous()):
            raise ValueError("lengths must be a contiguous CUDA int64 vector")

    def _metadata(self, n, device, positions, slots, tables, lengths):
        b = self._check_slots(slots, device)
        if n == 0 or n % b:
            raise ValueError("rows must be a nonempty sequence-major rectangular batch")
        t = n // b
        self._check_positions(positions, n, device)
        context = self._check_tables(tables, device)
        self._check_lengths(lengths, b, t, device)
        return b, t, context

    @staticmethod
    def _check_row(name, value, shape, device):
        if (value.shape != shape or value.dtype != torch.bfloat16 or value.device != device
                or value.stride(-1) != 1):
            raise ValueError(f"{name} must be CUDA BF16 with contiguous head dimensions")

    def _check_rows(self, q, k, v, gate):
        if q.ndim != 3 or q.shape[1:] != (self.num_query_heads, self.head_dim):
            raise ValueError("q has an invalid shape")
        n, device = len(q), self.keys.device
        self._check_row("q", q, (n, self.num_query_heads, self.head_dim), device)
        self._check_row("k", k, (n, self.num_kv_heads, self.head_dim), device)
        self._check_row("v", v, (n, self.num_kv_heads, self.head_dim), device)
        if gate is not None:
            self._check_row("gate", gate, q.shape, device)
        return n, device

    def __call__(self, q, k, v, positions, slots, tables, lengths=None, *, gate=None):
        n, device = self._check_rows(q, k, v, gate)
        b, t, context = self._metadata(n, device, positions, slots, tables, lengths)
        h, kv, d, group = self.num_query_heads, self.num_kv_heads, self.head_dim, self.group
        page, count = self.block_size, tables.size(1)
        length_ptr = positions if lengths is None else lengths
        _write_pages[(n, kv)](k, v, positions, slots, tables, length_ptr, self.keys, self.values,
            t, page, count, tables.size(0), self.num_pages, context, kv, d,
            k.stride(0), k.stride(1), v.stride(0), v.stride(1), lengths is not None, num_warps=4)
        out = q.new_empty((n, h, d))
        gate_ptr = q if gate is None else gate
        gate_row, gate_head = ((0, 0) if gate is None else (gate.stride(0), gate.stride(1)))
        scale = math.log2(math.e) / math.sqrt(d)
        if t == 1 and lengths is None:
            splits = 4
            partial = torch.empty((b, kv, splits, 8, d), device=device, dtype=torch.float32)
            stats = torch.empty((b, kv, splits, 8, 3), device=device, dtype=torch.float32)
            _decode_parts[(b, kv, splits)](q, positions, slots, tables, self.keys, self.values,
                partial, stats, page, count, tables.size(0), self.num_pages, context,
                h, kv, group, d, q.stride(0), q.stride(1), scale, splits, 32,
                num_warps=2, num_stages=2)
            _decode_finish[(b, kv)](partial, stats, gate_ptr, out, gate_row, gate_head,
                                    h, kv, group, d, gate is not None, splits, num_warps=4)
        else:
            _prefill[(b, kv, triton.cdiv(t, 2))](q, gate_ptr, positions, slots, tables, lengths,
                self.keys, self.values, out, t, page, count, tables.size(0), self.num_pages,
                context, h, kv, group, d, q.stride(0), q.stride(1), scale, gate_row, gate_head,
                gate is not None, 32, num_warps=4, num_stages=2)
        return out
