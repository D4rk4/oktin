"""Batch-one chunked Gated DeltaNet for the 35B-A3B Thor prefill.

WY representation by Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen and
Yoon Kim (https://arxiv.org/abs/2406.06484). Gated DeltaNet by Songlin Yang,
Jan Kautz and Ali Hatamizadeh (https://arxiv.org/abs/2412.06464).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _mul(a, b):
    return a * b


@triton.jit
def _prepare(QKV, Decay, Beta, Factors, N):
    # One 32-token triangular system for each value head. The two value
    # heads sharing each Q/K pair have different gates and different systems.
    block = tl.program_id(0)
    head = block % 32
    i = tl.arange(0, 32)
    t = block // 32 * 32 + i
    col = tl.arange(0, 128)
    x = QKV + t[:, None] * 8192 + (head // 2) * 128 + col[None, :]
    k = tl.load(x + 2048, t[:, None] < N, 0.)
    q = tl.load(x, t[:, None] < N, 0.)
    kf, qf = k.to(tl.float32), q.to(tl.float32)
    ks = tl.rsqrt(tl.sum(kf * kf, 1) + 1e-6)
    qs = tl.rsqrt(tl.sum(qf * qf, 1) + 1e-6) * (128. ** -.5)
    decay = tl.load(Decay + t * 32 + head, t < N, 1.)
    beta = tl.load(Beta + t * 32 + head, t < N, 0.)

    # D[i,j] is the product of decays after j through i. Products handle
    # complete resets, including underflow to zero, without taking ratios.
    lower = i[:, None] > i[None, :]
    d = tl.associative_scan(tl.where(lower, decay[:, None], 1.), 0, _mul)
    prefix = tl.associative_scan(decay, 0, _mul)
    tail = tl.sum(tl.where(i[:, None] == 31, d, 0.), 0)
    gram = tl.dot(k, tl.trans(k)) * ks[:, None] * ks[None, :]
    neg = tl.where(lower, -beta[:, None] * d * gram, 0.)
    # Start with 2x2 diagonal inverses. Merge adjacent triangular blocks
    # by filling only the lower-left quadrant with -D^-1 C A^-1.
    diff = i[:, None] ^ i[None, :]
    inv = (diff == 0).to(tl.float32) + tl.where(diff == 1, neg, 0.)
    for level in tl.static_range(1, 5):
        cross = tl.where((diff >> level) == 1, neg, 0.)
        right = tl.dot(cross, inv, input_precision="ieee")
        inv = tl.dot(inv, right, inv, input_precision="ieee")
    scores = tl.dot(q, tl.trans(k)) * qs[:, None] * ks[None, :] * d
    base = Factors + block * (2 * 32 + 4) * 32
    ij = i[:, None] * 32 + i[None, :]
    tl.store(base + ij, inv * beta[None, :])
    tl.store(base + 1024 + ij, tl.where(i[:, None] >= i[None, :], scores, 0.))
    tl.store(base + 2048 + i, prefix * ks)
    tl.store(base + 2080 + i, prefix * qs)
    tl.store(base + 2112 + i, tail * ks)
    tl.store(base + 2144 + i, prefix)


@triton.jit
def _project(x, y):
    # x is an original BF16 Q/K tile. Split the FP32 operand into three
    # BF16 parts, accumulating the smallest contribution first in FP32.
    hi = y.to(tl.bfloat16)
    remainder = y - hi.to(tl.float32)
    mid = remainder.to(tl.bfloat16)
    lo = (remainder - mid.to(tl.float32)).to(tl.bfloat16)
    return tl.dot(x, hi, tl.dot(x, mid, tl.dot(x, lo)))


@triton.jit
def _advance(QKV, Factors, State, Out, Trace, N):
    # Keep one disjoint [value, key] tile in FP32 across all chunks.
    head = tl.program_id(1)
    i = tl.arange(0, 32)
    v = tl.program_id(0) * 32 + i
    k = tl.arange(0, 128)
    slot = (head * 128 + v[:, None]) * 128 + k[None, :]
    state = tl.load(State + slot)
    ij = i[:, None] * 32 + i[None, :]
    for block in range(tl.cdiv(N, 32)):
        base = Factors + (block * 32 + head) * (2 * 32 + 4) * 32
        t = block * 32 + i
        x = QKV + t[:, None] * 8192
        key = x + (head // 2) * 128 + k[None, :]
        mask = t[:, None] < N
        keys = tl.load(key + 2048, mask, 0.)
        values = tl.load(x + 4096 + head * 128 + v[None, :], mask, 0.).to(tl.float32)
        # Solve all residuals against the state entering this chunk.
        prediction = _project(keys, tl.trans(state))
        residual = values - prediction * tl.load(base + 2048 + i)[:, None]
        update = tl.dot(tl.load(base + ij), residual, input_precision="ieee")
        queries = tl.load(key, mask, 0.)
        prior = _project(queries, tl.trans(state))
        output = tl.dot(tl.load(base + 1024 + ij), update,
                        prior * tl.load(base + 2080 + i)[:, None], input_precision="ieee")
        tl.store(Out + t[:, None] * 4096 + head * 128 + v[None, :], output, mask)
        weighted = update * tl.load(base + 2112 + i)[:, None]
        state = state * tl.load(base + 2175) + tl.trans(_project(tl.trans(keys), weighted))
        if Trace is not None:
            tl.store(Trace + block * 32 * 128 * 128 + slot, state)
    tl.store(State + slot, state)


def chunk_gdn(qkv, decay, beta, state, out, trace=None):
    """Write BF16 outputs and update the worker's existing FP32 state in place."""
    n = len(qkv)
    chunks = triton.cdiv(n, 32)
    if not 1 <= n <= 4096:
        raise ValueError("GDN prefill requires 1 to 4096 tokens")
    tensors = [(qkv, (n, 8192), torch.bfloat16), (decay, (n, 32), torch.float32),
               (beta, (n, 32), torch.float32), (state, (32, 128, 128), torch.float32),
               (out, (n, 32, 128), torch.bfloat16)]
    if trace is not None:
        tensors.append((trace, (chunks, 32, 128, 128), torch.float32))
    for tensor, shape, dtype in tensors:
        if (tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous()
                or tensor.device != qkv.device):
            raise ValueError("invalid chunked GDN buffers")
    factors = state.new_empty(chunks, 32, 68, 32)
    _prepare[(chunks * 32,)](qkv, decay, beta, factors, n)
    _advance[(4, 32)](qkv, factors, state, out, trace, n, num_stages=1)
