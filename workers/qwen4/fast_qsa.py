"""Opt-in Qwen4 35B prefill on Thor, with compact group IDs throughout.

Online softmax and tiled attention follow Tri Dao, Daniel Y. Fu, Stefano
Ermon, Atri Rudra and Christopher Ré, https://arxiv.org/abs/2205.14135.
"""
import torch
import triton
import triton.language as tl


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
def _online(Q, Gate, K, V, Groups, Pos, Out, Context, GateRow, GateHead, B: tl.constexpr):
    row = tl.program_id(0)
    kv = tl.program_id(1)
    h = tl.arange(0, 8)
    d = tl.arange(0, 256)
    head = 8 * kv + h[:, None]
    offset = row * 4096 + head * 256 + d[None, :]
    q = tl.load(Q + offset)
    length = tl.load(Pos + row).to(tl.int32) + 1
    done = length // 4
    maximum = tl.full((8,), -1.e20, tl.float32)
    denominator = tl.zeros((8,), tl.float32)
    y = tl.zeros((8, 256), tl.float32)
    # A full final group has no tail. Avoid reading a dummy K/V tile.
    for tile in range(2048 // B + (length % 4 != 0).to(tl.int32)):
        col = B * tile + tl.arange(0, B)
        # A partial group is never in the shortlist. At most three
        # uncompressed suffix tokens follow the 512 complete groups.
        group = tl.load(Groups + row * 512 + col // 4, col < 2048, 0).to(tl.int32)
        idx = tl.where(col < 2048, group * 4 + col % 4, done * 4 + col - 2048)
        live = tl.where(col < 2048, (group >= 0) & (group < done), idx < length)
        live = live & (idx >= 0) & (idx < Context)
        addr = (tl.where(live, idx, 0)[:, None] * 2 + kv) * 256 + d[None, :]
        k = tl.load(K + addr)
        v = tl.load(V + addr)
        z = tl.dot(q, tl.trans(k)) * (1.4426950408889634 / 16.)
        z = tl.where(live[None, :], z, -1.e20)
        new_max = tl.maximum(maximum, tl.max(z, 1))
        scale = tl.exp2(maximum - new_max)
        w = tl.where(live[None, :], tl.exp2(z - new_max[:, None]), 0.)
        y = tl.dot(w.to(tl.bfloat16), v, y * scale[:, None])
        denominator = denominator * scale + tl.sum(w, 1)
        maximum = new_max

    inv = 1. / tl.maximum(denominator, 1.e-20)
    out = (y * inv[:, None]).to(tl.bfloat16)
    gate = tl.load(Gate + row * GateRow + head * GateHead + d[None, :])
    tl.store(Out + offset, out.to(tl.float32) * tl.sigmoid(gate.to(tl.float32)))


def prefill(q, gate, keys, values, groups, pos):
    out = torch.empty_like(q)
    _online[(len(q), 2)](q, gate, keys, values, groups, pos, out, len(keys),
                         gate.stride(0), gate.stride(1), 32, num_warps=2, num_stages=3)
    return out.view(len(q), -1)
