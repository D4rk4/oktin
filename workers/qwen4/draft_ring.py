"""DFlash2 sliding-window attention on Thor.

Online normalization follows FlashAttention from Tri Dao, Daniel Y. Fu,
Stefano Ermon, Atri Rudra and Christopher Ré https://arxiv.org/abs/2205.14135
"""
import torch
import triton
import triton.language as tl

from verify_io import _inv


@triton.jit
def _rotate(X, W, Cos, Sin, Out, Stride, eps, H: tl.constexpr):
    row = tl.program_id(0)
    tok = row // H
    d = tl.arange(0, 128)
    src = X + tok * Stride + (row % H) * 128
    inv = _inv(src, eps, 128)
    a = (tl.load(src + d).to(tl.float32) * inv * tl.load(W + d)).to(tl.bfloat16)
    p = d ^ 64
    b = (tl.load(src + p).to(tl.float32) * inv * tl.load(W + p)).to(tl.bfloat16)
    offset = tok * 64 + d % 64
    main = (a.to(tl.float32) * tl.load(Cos + offset)).to(tl.bfloat16).to(tl.float32)
    cross = (b.to(tl.float32) * tl.load(Sin + offset)).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + row * 128 + d, main + tl.where(d < 64, -cross, cross))


def rotate(x, weight, angles, eps):
    out = x.new_empty(x.shape)
    _rotate[(len(x) * x.size(1),)](x, weight, *angles, out, x.stride(0), eps,
                                  x.size(1), num_warps=1, enable_fp_fusion=False)
    return out


@triton.jit
def _attend(Q, K, V, View, Mask, Out, N: tl.constexpr, ROWS: tl.constexpr, B: tl.constexpr):
    # Two adjacent query tokens share each grouped KV tile.
    group = tl.program_id(0)
    head = tl.arange(0, 8 * ROWS)
    token = tl.program_id(1) * ROWS + head // 8
    idx = token * 16 + group * 8 + head % 8
    dim = tl.arange(0, 128)
    query = tl.load(Q + idx[:, None] * 128 + dim[None, :])
    high = tl.full((8 * ROWS,), -1.e20, tl.float32)
    total = tl.full((8 * ROWS,), 0., tl.float32)
    output = tl.full((8 * ROWS, 128), 0., tl.float32)
    for i in tl.range(0, N, B):
        col = i + tl.arange(0, B)
        slot = tl.load(View + col, col < N, tl.load(View))
        offset = (slot[:, None] * 2 + group) * 128 + dim[None, :]
        key = tl.load(K + offset)
        value = tl.load(V + offset)
        active = tl.load(Mask + token[:, None] * N + col[None, :], col[None, :] < N, 0)
        scores = tl.dot(query, tl.trans(key)) * 0.1275174308245987  # log2(e) / sqrt(128)
        scores = tl.where(active, scores, -1.e20)
        peak = tl.maximum(high, tl.max(scores, 1))
        prev = tl.exp2(high - peak)
        prob = tl.where(active, tl.exp2(scores - peak[:, None]), 0.)
        output = tl.dot(prob.to(tl.bfloat16), value, output * prev[:, None])
        total = total * prev + tl.sum(prob, 1)
        high = peak
    tl.store(Out + idx[:, None] * 128 + dim[None, :], output / total[:, None])


def attend(q, k, v, view, mask):
    out = torch.empty_like(q)
    _attend[(2, 4)](q, k, v, view, mask, out, mask.shape[1], 2, 128, num_warps=4, num_stages=2)
    return out.flatten(1)
