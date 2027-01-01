"""Short verification operations on Thor. Keep each BF16 rounding boundary."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _gates(A, B, Bias, Rate, Decay, Beta, N: tl.constexpr):
    idx = tl.arange(0, 256)
    col = idx % 32
    addr = idx // 32 * 64 + col
    a = tl.load(A + addr, idx < N, 0.).to(tl.float32)
    b = tl.load(B + addr, idx < N, 0.).to(tl.float32)
    v = a + tl.load(Bias + col)
    soft = tl.where(v > 20., v, libdevice.log1p(libdevice.exp(v)))
    tl.store(Decay + idx, libdevice.exp(soft * tl.load(Rate + col)), idx < N)
    tl.store(Beta + idx, tl.div_rn(1., 1. + libdevice.exp(-b)), idx < N)


def gates(a, b, bias, rate):
    out = a.new_empty((2, len(a), 32), dtype=torch.float32)
    decay, beta = out.unbind()
    _gates[(1,)](a, b, bias, rate, decay, beta, len(a) * 32, num_warps=4, enable_fp_fusion=False)
    return decay, beta


@triton.jit
def _conv(Pad, W, Out):
    row = tl.program_id(0)
    d = tl.program_id(1) * 256 + tl.arange(0, 256)
    acc = tl.full((256,), 0., tl.float32)
    for i in tl.static_range(4):
        x = tl.load(Pad + (row + i) * 8192 + d)
        gain = tl.load(W + i * 8192 + d)
        acc += x.to(tl.float32) * gain.to(tl.float32)
    tl.store(Out + row * 8192 + d, tl.div_rn(acc, 1. + libdevice.exp(-acc)))


def conv(padded, w):
    # append_history owns the input buffer until verification commits a prefix.
    result = padded.new_empty((len(padded) - 3, 8192))
    _conv[(len(result), 32)](padded, w, result, num_warps=2)
    return result


@triton.jit
def _expand(Ids, Pos, Rows, Valid):
    row = tl.program_id(0)
    i = tl.program_id(1) * 256 + tl.arange(0, 256)
    pos = tl.load(Pos + row)
    group = tl.load(Ids + row * 512 + i // 4, i < 2048, 0)
    complete = (pos + 1) // 4
    src = tl.where(i < 2048, group * 4 + i % 4, complete * 4 + i - 2048)
    ok = tl.where(i < 2048, group < complete, src <= pos)
    dst = row * 2051 + i
    tl.store(Rows + dst, tl.where(ok, src, 0), i < 2051)
    tl.store(Valid + dst, ok, i < 2051)


def expand(ids, pos):
    rows = ids.new_empty(len(pos), 2051)
    valid = rows.new_empty(rows.shape, dtype=torch.bool)
    _expand[(len(pos), 9)](ids, pos, rows, valid, num_warps=2)
    return rows, valid


@triton.jit
def _rotate(X, W, Inv, Cos, Sin, Out, Stride, HeadStride, H: tl.constexpr, D: tl.constexpr, KEY: tl.constexpr):
    row = tl.program_id(0)
    tok = row // H
    d = tl.arange(0, D)
    src = X + tok * Stride + (row % H) * HeadStride
    s = tl.load(Inv + row)
    x = tl.load(src + d).to(tl.float32)
    a = (x * s * tl.load(W + d)).to(tl.bfloat16).to(tl.float32)
    p = d ^ 32
    y = tl.load(src + p, d < 64, 0.).to(tl.float32)
    b = (y * s * tl.load(W + p, d < 64, 0.)).to(tl.bfloat16).to(tl.float32)
    angle = tok * 32 + d % 32
    c = tl.load(Cos + angle, d < 64, 1.)
    sn = tl.load(Sin + angle, d < 64, 0.)
    main = a * c
    cross = b * sn
    if D == 128:
        if KEY:
            main = tl.where(d >= 32, main.to(tl.bfloat16).to(tl.float32), main)
            cross = tl.where(d < 32, cross.to(tl.bfloat16).to(tl.float32), cross)
        else:
            cross = cross.to(tl.bfloat16).to(tl.float32)
    tl.store(Out + row * D + d, main + tl.where(d < 32, -cross, cross))


def rotate(x, gain, angles, eps, *, key=False):
    # The padded PyTorch reduction is part of the numeric contract.
    n, h, d = x.shape
    padded = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 8 - n)) if n < 8 else x
    inv = torch.rsqrt(padded.float().square().mean(-1, keepdim=True) + eps)
    out = x.new_empty(x.shape)
    _rotate[(n * h,)](x, gain, inv, *angles, out, x.stride(0), x.stride(1), h, d, key,
                       num_warps=1, enable_fp_fusion=False)
    return out
