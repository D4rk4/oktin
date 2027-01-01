"""Opt-in Qwen4 sparse attention and cache gathers.

Online softmax and tiled attention follow Tri Dao, Daniel Y. Fu, Stefano
Ermon, Atri Rudra and Christopher Ré, https://arxiv.org/abs/2205.14135.
The short path follows vLLM's Qwen4Exp split-K and BF16 gate boundary
(vllm/models/qwen4_exp/nvidia/ops/qsa.py, g647a76866 and gfb3ddf7fb).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack_cache(Cache, Rows, Out, Context, KV: tl.constexpr, WIDTH: tl.constexpr,
                KEY: tl.constexpr):
    # Each program copies 16 selected rows of one KV head.
    batch = tl.program_id(1)
    col = tl.arange(0, 256)
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    keep = row < WIDTH
    ids = tl.load(Rows + (batch // KV).to(tl.int64) * WIDTH + row, keep, 0)
    src = (ids * KV + batch % KV) * 256
    valid = keep & (ids >= 0) & (ids < Context)
    vals = tl.load(Cache + src[:, None] + col[None, :], valid[:, None], 0.)
    # Full chunks can address more than 2**31 BF16 elements.
    dest = Out + batch.to(tl.int64) * (256 * WIDTH)
    if KEY:
        tl.store(dest + col[:, None] * WIDTH + row[None, :], tl.trans(vals), keep[None, :])
    else:
        tl.store(dest + row[:, None] * 256 + col[None, :], vals, keep[:, None])


def pack_cache(cache, rows, *, key):
    """Gather directly into the contiguous batch layout used by PyTorch matmul."""
    n, width = rows.shape
    context, kv, dim = cache.shape
    if (not cache.is_cuda or cache.device != rows.device or cache.dtype != torch.bfloat16
            or rows.dtype != torch.long or not cache.is_contiguous() or not rows.is_contiguous()
            or dim != 256 or not 0 < n * kv <= 65535 or not 0 < width <= 65536):
        raise ValueError("invalid packed QSA cache layout")
    shape = (dim, width) if key else (width, dim)
    out = cache.new_empty((n, kv, *shape))
    _pack_cache[(triton.cdiv(width, 16), n * kv)](
        cache, rows, out, context, kv, width, key, num_warps=4)
    return out


@triton.jit
def _prepare(X, Gain, C, S, Out, stride, head_stride, eps, HEADS: tl.constexpr):
    # One head per program. Pairs in the first 64 elements
    # are separated by 32 features in Qwen4's non-interleaved rotary layout.
    row = tl.program_id(0)
    d = tl.arange(0, 256)
    src = X + (row // HEADS * stride + row % HEADS * head_stride)
    x = tl.load(src + d).to(tl.float32)
    w = tl.load(Gain + d)
    inv = tl.rsqrt(tl.sum(x * x, 0) / 256. + eps)
    a = (x * inv * w).to(tl.bfloat16).to(tl.float32)
    partner = d ^ 32
    z = tl.load(src + partner, d < 64, 0.).to(tl.float32)
    v = tl.load(Gain + partner, d < 64, 0.)
    b = (z * inv * v).to(tl.bfloat16).to(tl.float32)
    idx = (row // HEADS * 32) + (d % 32)
    c = tl.load(C + idx, d < 64, 1.)
    s = tl.load(S + idx, d < 64, 0.)
    y = a * c + tl.where(d < 32, -b, b) * s
    tl.store(Out + row * 256 + d, y)


def prepare(x, gain, angles, eps):
    y = x.new_empty(x.shape)
    _prepare[(len(x) * x.size(1),)](x, gain, *angles, y, x.stride(0), x.stride(1), eps, x.size(1),
                                     num_warps=1)
    return y


@triton.jit
def _head_sum(query, key, R: tl.constexpr, B: tl.constexpr, PAIRED: tl.constexpr):
    x = tl.maximum(tl.dot(query, tl.trans(key)), 0.)
    # Match the native indexer's left-to-right FP32 sum. A tree
    # reduction can change the cutoff when many groups are close.
    even, odd = tl.split(tl.permute(tl.reshape(x, (R, 2, 2, B)), (0, 3, 1, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    if PAIRED:
        total = (a + c) + (b + d)
    else:
        total = ((a + b) + c) + d
    return total


@triton.jit
def _index(Q, K, End, Out, N, M, Width, R: tl.constexpr, B: tl.constexpr, T: tl.constexpr,
           PAIRED: tl.constexpr, FOLD: tl.constexpr = 1):
    row = tl.program_id(0) * R + tl.arange(0, R)
    head = tl.program_id(0) * (4 * R) + tl.arange(0, 4 * R)
    dim = tl.arange(0, 128)
    end = tl.load(End + row, row < N, 0)
    query = tl.load(Q + head[:, None] * 128 + dim[None, :], head[:, None] < N * 4, 0.)
    start = tl.program_id(1) * (B * T)
    for i in tl.range(T, num_stages=2):
        col = start + i * B + tl.arange(0, B)
        key = tl.load(K + col[:, None] * 128 + dim[None, :], col[:, None] < M, 0.)
        total = _head_sum(query, key, R, B, PAIRED)
        score = tl.where(col[None, :] < end[:, None], total, -float('inf'))
        if FOLD > 1:
            block = start // FOLD + i * (B // FOLD) + tl.arange(0, B // FOLD)
            best = tl.max(tl.reshape(score, (R, B // FOLD, FOLD)), 2)
            tl.store(Out + row[:, None] * Width + block[None, :], best,
                     (row[:, None] < N) & (block[None, :] < Width))
        else:
            tl.store(Out + row[:, None] * Width + col[None, :], score,
                     (row[:, None] < N) & (col[None, :] < Width))


@triton.jit
def _order(Scores, Winners, End, Out, Width, B: tl.constexpr, SORT_IDS: tl.constexpr = False):
    row = tl.program_id(0)
    slot = row * 512 + tl.arange(0, 512)
    if tl.load(End + row) < 512:
        # All available groups, then -inf slots masked by the attention.
        tl.store(Out + slot, tl.arange(0, 512))
        return
    ids = tl.load(Winners + slot)
    scores = Scores + row * Width
    value = tl.load(scores + ids, (ids >= 0) & (ids < Width), -float('inf'))
    cutoff = tl.min(value, 0)
    # Scores above the cutoff all belong to the result. Sort just the
    # returned IDs, then take ties from the original row in increasing order.
    greater = value > cutoff
    first = tl.sort(tl.where(greater, ids, Width))
    higher = tl.sum(greater.to(tl.int32), 0)
    tl.store(Out + slot, first, tl.arange(0, 512) < higher)
    # Stop as soon as the earliest ties fill the remaining slots.
    found = higher
    i = tl.full((), 0, tl.int32)
    while (found < 512) & (i < Width):
        col = i + tl.arange(0, B)
        current = tl.load(scores + col, col < Width, -float('inf'))
        match = current == cutoff
        matches = tl.sum(match.to(tl.int32), 0)
        if matches > 0:
            dst = found + tl.cumsum(match.to(tl.int32), 0) - 1
            tl.store(Out + row * 512 + dst, col, match & (dst < 512))
            found += matches
        i += B
    if SORT_IDS:
        # A second pass over these ranges must see the original ID order,
        # including the earliest ties that were appended above.
        tl.debug_barrier()
        tl.store(Out + slot, tl.sort(tl.load(Out + slot)))


def select(q, pool, complete, *, paired=False):
    """Return torch.topk(sorted=False) group order with bounded scratch."""
    import vllm._custom_ops  # registers the low-level persistent_topk operator
    from numerics import enabled

    if len(pool) > 4096 and enabled("OKTIN_Q4_POOLED_INDEX"):
        from pooled_index import select_pooled
        return select_pooled(q, pool, complete, paired=paired)

    n, m = len(q), len(pool)
    width = triton.cdiv(m, 4) * 4
    rows = min(n, (512 << 20) // (4 * width))
    scores = q.new_empty((rows, width), dtype=torch.float32)
    winners = q.new_empty((rows, 512), dtype=torch.int32)
    chosen = complete.new_empty((n, 512))
    workspace = q.new_empty(1 << 20, dtype=torch.uint8)
    keys = pool.bfloat16()
    for start in range(0, n, rows):
        size = min(rows, n - start)
        end = complete[start:start + size].int()
        _index[(triton.cdiv(size, 32), triton.cdiv(width, 1024))](
            q[start:], keys, end, scores, size, m, width, 32, 64, 16, paired, num_warps=4)
        torch.ops._C.persistent_topk(scores[:size], end, winners[:size], workspace, 512, width)
        _order[(size,)](scores, winners, end, chosen[start:], width, 512, num_warps=4)
    return chosen


@triton.jit
def _store_fp8(K, V, Keys, Values, Pos, StrideK, StrideV, Heads: tl.constexpr):
    row, h = tl.program_id(0), tl.program_id(1)
    col = h * 256 + tl.arange(0, 256)
    dst = tl.load(Pos + row).to(tl.int64) * (Heads * 256) + col
    k = tl.load(K + row * StrideK + col).to(tl.float32)
    v = tl.load(V + row * StrideV + col).to(tl.float32)
    tl.store(Keys + dst, tl.clamp(k, -448., 448.))
    tl.store(Values + dst, tl.clamp(v, -448., 448.))


def store_fp8(k, v, keys, values, pos):
    """Write the rotated key and the strided value directly, at unit scale."""
    n, heads, dim = k.shape
    if (dim != 256 or k.shape != v.shape or pos.shape != (n,) or not pos.is_contiguous()
            or pos.dtype not in (torch.int32, torch.int64)
            or k.dtype != torch.bfloat16 or v.dtype != k.dtype
            or keys.dtype != torch.float8_e4m3fn or values.dtype != keys.dtype
            or keys.shape != (len(keys), heads, dim) or values.shape != keys.shape
            or not keys.is_contiguous() or not values.is_contiguous()
            or any(t.stride(-1) != 1 or (heads > 1 and t.stride(1) != dim) for t in (k, v))):
        raise ValueError("invalid unit-scale E4M3 QSA layout")
    _store_fp8[(n, heads)](k, v, keys, values, pos, k.stride(0), v.stride(0), heads, num_warps=2)


@triton.jit
def _online(Q, Gate, K, V, Groups, Pos, Out, LSE, Context, GateRow, GateHead,
            KV: tl.constexpr, G: tl.constexpr, H: tl.constexpr, B: tl.constexpr,
            SPLITS: tl.constexpr):
    row = tl.program_id(0)
    kv = tl.program_id(1)
    # G queries share one KV head. Mask padding within that group, including
    # the last four lanes of a 16-row tile when G == 12.
    h = tl.arange(0, H)
    part = tl.program_id(2) % SPLITS
    if G > H:
        h += tl.program_id(2) // SPLITS * H
    d = tl.arange(0, 256)
    head = G * kv + h[:, None]
    offset = (row * (KV * G) + head) * 256 + d[None, :]
    if G % H:
        q = tl.load(Q + offset, h[:, None] < G, 0.)
    else:
        q = tl.load(Q + offset)
    length = tl.load(Pos + row).to(tl.int32) + 1
    done = length // 4
    maximum = tl.full((H,), -1.e20, tl.float32)
    denominator = tl.zeros((H,), tl.float32)
    y = tl.zeros((H, 256), tl.float32)
    # A full final group has no tail. Avoid reading a dummy K/V tile.
    tiles = 2048 // B + (length % 4 != 0).to(tl.int32)
    for tile in range(part, tiles, SPLITS):
        col = B * tile + tl.arange(0, B)
        # A partial group is never in the shortlist. At most three
        # uncompressed suffix tokens follow the 512 complete groups.
        group = tl.load(Groups + row * 512 + col // 4, col < 2048, 0).to(tl.int32)
        idx = tl.where(col < 2048, group * 4 + col % 4, done * 4 + col - 2048)
        live = tl.where(col < 2048, (group >= 0) & (group < done), idx < length)
        live = live & (idx >= 0) & (idx < Context)
        token = tl.where(live, idx, 0)
        if KV > 8:
            # The cache can span more than 2**31 elements at 1M tokens.
            token = token.to(tl.int64)
        addr = (token[:, None] * KV + kv) * 256 + d[None, :]
        k = tl.load(K + addr)
        v = tl.load(V + addr)
        if K.dtype.element_ty == tl.bfloat16:
            z = tl.dot(q, tl.trans(k)) * (1.4426950408889634 / 16.)
        else:
            z = tl.dot(q.to(tl.float16), tl.trans(k.to(tl.float16))) * (1.4426950408889634 / 16.)
        z = tl.where(live[None, :], z, -1.e20)
        new_max = tl.maximum(maximum, tl.max(z, 1))
        scale = tl.exp2(maximum - new_max)
        w = tl.where(live[None, :], tl.exp2(z - new_max[:, None]), 0.)
        if K.dtype.element_ty == tl.bfloat16:
            y = tl.dot(w.to(tl.bfloat16), v, y * scale[:, None])
        else:
            y = tl.dot(w.to(tl.float16), v.to(tl.float16), y * scale[:, None])
        denominator = denominator * scale + tl.sum(w, 1)
        maximum = new_max

    inv = 1. / tl.maximum(denominator, 1.e-20)
    if SPLITS > 1:
        # Merge normalized partials by their log mass. An empty split
        # contributes zero even if it contains masked groups before the tail.
        index = (row * (KV * G) + G * kv + h) * SPLITS + part
        mass = maximum + tl.math.log2(tl.maximum(denominator, 1.e-20))
        tl.store(LSE + index, tl.where(denominator > 0., mass, -float('inf')), h < G)
        tl.store(Out + index[:, None] * 256 + d[None, :], y * inv[:, None], h[:, None] < G)
        return
    out = (y * inv[:, None]).to(tl.bfloat16)
    gate_ptr = Gate + row * GateRow + head * GateHead + d[None, :]
    if G % H:
        gate = tl.load(gate_ptr, h[:, None] < G, 0.)
    else:
        gate = tl.load(gate_ptr)
    result = out.to(tl.float32) * tl.sigmoid(gate.to(tl.float32))
    if G % H:
        tl.store(Out + offset, result, h[:, None] < G)
    else:
        tl.store(Out + offset, result)


@triton.jit
def _gate(Y, LSE, Gate, Out, token_stride, head_stride, HEADS: tl.constexpr,
          SPLITS: tl.constexpr, SPAN: tl.constexpr):
    head = tl.program_id(0)
    col = tl.arange(0, 256)
    offset = head * 256 + col
    gate = Gate + (head // HEADS * token_stride + head % HEADS * head_stride)
    g = tl.load(gate + col).to(tl.float32)
    if SPLITS > 1:
        # Pad the reduction lanes only. The scratch buffer has SPLITS rows.
        lane = tl.arange(0, SPAN)
        part = head * SPLITS + lane
        mass = tl.load(LSE + part, lane < SPLITS, -float("inf"))
        w = tl.exp2(mass - tl.maximum(tl.max(mass, 0), -1.e20))
        partial = tl.load(Y + part[:, None] * 256 + col[None, :], lane[:, None] < SPLITS, 0.)
        acc = tl.sum(partial * w[:, None], 0) / tl.maximum(tl.sum(w, 0), 1.e-20)
        y = acc.to(tl.bfloat16).to(tl.float32)
    else:
        y = tl.load(Y + offset).to(tl.float32)
    tl.store(Out + offset, y * tl.sigmoid(g))


def apply_gate(y, gate):
    """Match the compact path without materializing contiguous QSA gates."""
    if (gate.ndim != 3 or gate.shape[-1] != 256 or gate.stride(-1) != 1
            or y.shape != (len(gate), gate.size(1) * 256) or not y.is_contiguous()
            or gate.dtype != y.dtype or gate.device != y.device):
        raise ValueError("invalid QSA gate layout")
    out = torch.empty_like(y)
    _gate[(len(y) * gate.size(1),)](y, y, gate, out, gate.stride(0), gate.stride(1),
                                     gate.size(1), 1, 1, num_warps=1)
    return out


def _thor_tiles(n, kv):
    """Keep the BF16 probability rounding boundaries of Qwen4Exp on SM110."""
    # One program covers a query row and one KV head. vLLM g647a76866,
    # nvidia/ops/qsa.py::_select_config. Preserve an anchor's plan during
    # speculative verification even when more KV heads move a batch to a
    # different bucket. Return (keys per tile, independent partials, warps).
    jobs = (1 if n <= 8 else n) * kv
    for limit, layout in ((24, (32, 64, 4)), (32, (32, 16, 1)), (64, (32, 8, 1)),
                          (128, (32, 4, 1)), (256, (32, 8, 1)), (512, (64, 4, 2)),
                          (2048, (64, 1, 2))):
        if jobs <= limit:
            return layout
    return 32, 1, 2


def _grouped_tiles(n, kv):
    """Match the BF16 tile and split boundaries of vLLM gfb3ddf7fb on SM121."""
    # The number of independent partitions changes which probabilities
    # round to BF16 against the same running maximum before the PV product.
    jobs = n * kv
    for limit, layout in ((1, (64, 33, 8)), (2, (32, 48, 8)), (4, (64, 8, 8)),
                          (8, (32, 8, 4)), (24, (64, 2, 8)), (48, (32, 2, 8))):
        if jobs <= limit:
            return layout
    return 32, 1, 4


def prefill(q, gate, keys, values, groups, pos, *, match_tiles=True, grouped=False):
    n, heads, dim = q.shape
    kv = keys.size(1)
    if (dim != 256 or not 0 < kv <= heads or heads % kv
            or gate.shape != q.shape or gate.stride(-1) != 1
            or keys.shape != (len(keys), kv, dim) or values.shape != keys.shape
            or groups.shape != (n, 512) or pos.shape != (n,)
            or q.dtype != torch.bfloat16 or gate.dtype != q.dtype
            or keys.dtype not in (q.dtype, torch.float8_e4m3fn) or values.dtype != keys.dtype
            or not all(t.is_contiguous() for t in (q, keys, values, groups, pos))):
        raise ValueError("invalid compact QSA prefill layout")
    group = heads // kv
    tile = 8 if group <= 8 else 16
    out = torch.empty_like(q)
    plan = _grouped_tiles if grouped else _thor_tiles
    columns, splits, warps = plan(n, kv) if match_tiles else (32, 1, 2)
    partial = lse = out
    if splits > 1:
        partial = q.new_empty((n, heads, splits, dim), dtype=torch.float32)
        lse = q.new_empty((n, heads, splits), dtype=torch.float32)
    _online[(n, kv, triton.cdiv(group, tile) * splits)](
        q, gate, keys, values, groups, pos, partial, lse, len(keys),
        gate.stride(0), gate.stride(1), kv, group, tile, columns, splits,
        num_warps=warps, num_stages=2 if grouped or columns == 64 else 3)
    if splits > 1:
        _gate[(n * heads,)](partial, lse, gate, out, gate.stride(0), gate.stride(1),
                            heads, splits, triton.next_power_of_2(splits), num_warps=2 if grouped else 8)
    return out.view(n, -1)
