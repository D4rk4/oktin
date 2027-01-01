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


@triton.jit
def _columns(Q, Bank, Out, Stride, Width, N: tl.constexpr, H: tl.constexpr):
    # All four query heads share each contiguous panel of 128 group IDs.
    # BF16 only compresses storage. Keep the IEEE FMA order of the FP32 GEMM.
    head = tl.arange(0, H)
    group = tl.program_id(0) * 128 + tl.arange(0, 128)
    score = tl.full((H, 128), 0., tl.float32)
    for i in tl.range(0, 128, 32):
        col = i + tl.arange(0, 32)
        q = tl.load(Q + head[:, None] * 128 + col[None, :], head[:, None] < N * 4, 0.)
        k = tl.load(Bank + col[:, None] * Stride + group[None, :])
        score = tl.dot(q.to(tl.float32), k.to(tl.float32), score, input_precision="ieee")
    positive = tl.maximum(score, 0.)
    # PyTorch's length-four sum is left associative. A pairwise sum can
    # reorder tied rows even when the four individual dot products agree.
    pairs = tl.reshape(positive, (H // 4, 2, 2, 128))
    even, odd = tl.split(tl.permute(pairs, (0, 3, 1, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    token = tl.arange(0, H // 4)
    tl.store(Out + token[:, None] * Width + group[None, :], ((a + b) + c) + d,
             token[:, None] < N)


def column_scores(q, columns, width):
    out = q.new_empty((len(q), width), dtype=torch.float32)
    _columns[(width // 128,)](q, columns, out, columns.stride(0), width, len(q),
                             16 if len(q) <= 4 else 32, num_warps=4, num_stages=1)
    return out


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
def _closed(Raw, Pos, Freq, End, Group, Mean, Cos, Sin, Spare, N: tl.constexpr):
    row = tl.program_id(0)
    if row == 0:
        t = tl.arange(0, 8)
        end = (tl.load(Pos + t, t < N, 0) + 1) // 4
        tl.store(End + t, end, t < N)
    group = tl.load(Pos + 4 * row) // 4
    last = (tl.load(Pos + N - 1) + 1) // 4
    # Incomplete groups can contain rejected speculative rows. Read and
    # write only the spare slot until the fourth token has arrived.
    group = tl.where(group < last, group, Spare)
    tl.store(Group + row, group)
    d = tl.arange(0, 128)
    src = Raw + group * 512 + d
    total = tl.load(src).to(tl.float32)
    for k in tl.static_range(1, 4):
        total += tl.load(src + k * 128).to(tl.float32)
    tl.store(Mean + row * 128 + d, total * 0.25)
    col = tl.arange(0, 32)
    angle = tl.load(Freq + col) * (group * 4).to(tl.float32)
    cos = libdevice.cos(angle).to(tl.bfloat16)
    sin = libdevice.sin(angle).to(tl.bfloat16)
    tl.store(Cos + row * 32 + col, cos)
    tl.store(Sin + row * 32 + col, sin)


def close_groups(raw, pos, freq):
    count = (len(pos) + 3) // 4
    end, ids = torch.empty_like(pos), pos.new_empty(count)
    mean = raw.new_empty(count, 128)
    angles = freq.new_empty(2, count, 1, 32).unbind()
    _closed[(count,)](raw, pos, freq, end, ids, mean, *angles, len(raw) // 4 - 1,
                     len(pos), num_warps=1, enable_fp_fusion=False)
    return end, ids, mean, angles


@triton.jit
def _inv(src, eps, D: tl.constexpr):
    # CUDA mean reduces four adjacent FP32 values per lane. At 256 columns
    # each component is added to the one 128 columns away before the lane sum.
    i = tl.arange(0, 32) * 4
    local = tl.full((32,), 0., tl.float32)
    for j in tl.static_range(4):
        x = tl.load(src + i + j).to(tl.float32)
        square = x * x
        if D == 256:
            y = tl.load(src + i + j + 128).to(tl.float32)
            square += y * y
        local += square
    return tl.rsqrt(tl.sum(local, 0) * (1.0 / D) + eps)


@triton.jit
def _rotate(X, W, eps, Cos, Sin, Out, Stride, HeadStride, H: tl.constexpr, D: tl.constexpr, KEY: tl.constexpr):
    row = tl.program_id(0)
    tok = row // H
    d = tl.arange(0, D)
    src = X + tok * Stride + (row % H) * HeadStride
    s = _inv(src, eps, D)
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
    n, h, d = x.shape
    out = x.new_empty(x.shape)
    _rotate[(n * h,)](x, gain, eps, *angles, out, x.stride(0), x.stride(1), h, d, key,
                       num_warps=1, enable_fp_fusion=False)
    return out
