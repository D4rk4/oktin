"""Bulk Thor HC. Keep the two BF16 boundaries even when the stores disappear."""
import torch
import triton
import triton.language as tl

from gate_math import pack_groups


@triton.jit
def _prepare(X, Block, Scale, Weight, Y, Norm, Q, Scales, N, stride, step,
             EPS: tl.constexpr, ADD: tl.constexpr):
    row = tl.program_id(0)
    token = row // 4
    branch = row % 4
    col = tl.arange(0, 2048)
    idx = row * 2048 + col
    stream = tl.load(X + token * stride + branch * step + col).to(tl.float32)
    gain = tl.load(Weight + branch * 2048 + col).to(tl.float32)
    if ADD:
        block = tl.load(Block + token * 2048 + col).to(tl.float32)
        scale = tl.load(Scale + row)
        residual = tl.fma(block, scale, stream).to(tl.bfloat16)
        tl.store(Y + idx, residual)
        stream = residual.to(tl.float32)
    inv = tl.rsqrt(tl.sum(stream * stream, 0) * (1.0 / 2048) + EPS)
    unit = stream * inv
    normalized = tl.fma(unit, gain, unit).to(tl.bfloat16)
    tl.store(Norm + row, inv)
    data = tl.reshape(normalized.to(tl.float32), (16, 128))
    quant, scale = pack_groups(data, 16)
    tl.store(Scales + (branch * 16 + tl.arange(0, 16)) * N + token, scale)
    # A flat E4M3 store widens the RMS reduction's vector layout from 8 to
    # 16 elements on Thor, changing its reduction tree. Preserve the 2-D groups.
    loc = tl.arange(0, 16)[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(Q + row * 2048 + loc, quant)


@triton.jit
def _reduce(X, Weight, Inv, Gate, Out, stride, step, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    total = tl.full((B,), 0., tl.float32)
    for branch in tl.static_range(4):
        r = row * 4 + branch
        x = tl.load(X + row * stride + branch * step + col).to(tl.float32)
        gain = tl.load(Weight + branch * 2048 + col).to(tl.float32)
        unit = x * tl.load(Inv + r)
        value = tl.fma(unit, gain, unit).to(tl.bfloat16).to(tl.float32)
        gate = tl.load(Gate + r * 2048 + col).to(tl.float32)
        total = tl.fma(value, tl.sigmoid(gate), total)
    tl.store(Out + row * 2048 + col, total * 0.25)


def prepare(x, gain, eps, block, scale):
    # First-layer embeddings can have a zero stream stride. The next residual
    # is dense and never aliases its input. Only one FP32 inverse per row survives.
    n = len(x)
    if (x.shape[1:] != (4, 2048) or x.stride(-1) != 1 or x.dtype != torch.bfloat16
            or gain.shape != (4, 2048) or not gain.is_contiguous()):
        raise ValueError("unexpected HC stream layout")
    if block is not None and (block.shape != (n, 2048) or not block.is_contiguous()
                              or scale.shape != (n, 4, 1) or not scale.is_contiguous()):
        raise ValueError("unexpected HC update layout")
    y = x.new_empty(x.shape) if block is not None else x
    norm = x.new_empty(n, 4, dtype=torch.float32)
    q = x.new_empty(n, 8192, dtype=torch.float8_e4m3fn)
    s = x.new_empty(64, n, dtype=torch.float32)
    _prepare[(4 * n,)](x, block, scale, gain, y, norm, q, s, n, x.stride(0), x.stride(1),
                       eps, block is not None, num_warps=4)
    return y, norm, q, s.T


def reduce_streams(x, gain, inv, gate):
    y = x.new_empty(len(x), 2048)
    _reduce[(len(x), 4)](x, gain, inv, gate, y, x.stride(0), x.stride(1), 512, num_warps=4)
    return y


@triton.jit
def _mx_scales(S, index, col):
    # vLLM swizzles UE8M0 into 128-row tiles of two 4-scale panels.
    row = (index // 128) * 1024 + (index % 32) * 16 + (index // 32 % 4) * 4
    offsets = row[:, None] + (col // 4 * 512 + col % 4)[None, :]
    return tl.load(S + offsets)


@triton.jit
def _up_mix(A, AS, B, BS, X, Gain, Inv, Out, Stride, Step):
    # A full 128-row tile uses Thor's native scaled MMA. Smaller tiles can
    # lower to different accumulation and change BF16 gates near a midpoint.
    tok = tl.program_id(1) * 128 + tl.arange(0, 128)
    row = tl.program_id(0) * 64 + tl.arange(0, 64)
    mix = tl.full((128, 64), 0., tl.float32)
    for branch in tl.static_range(4):
        col = row + branch * 2048
        gate = tl.full((128, 64), 0., tl.float32)
        for part in tl.static_range(2):
            k = part * 128 + tl.arange(0, 128)
            d = part * 4 + tl.arange(0, 4)
            xq = tl.load(A + tok[:, None] * 256 + k[None, :])
            w = tl.load(B + col[:, None] * 256 + k[None, :])
            xs = _mx_scales(AS, tok, d)
            ws = _mx_scales(BS, col, d)
            gate = tl.dot_scaled(xq, xs, "e4m3", tl.trans(w), ws, "e4m3", gate)
        x = tl.load(X + tok[:, None] * Stride + branch * Step + row[None, :]).to(tl.float32)
        inv = tl.load(Inv + tok * 4 + branch)
        gain = tl.load(Gain + col).to(tl.float32)
        unit = x * inv[:, None]
        norm = tl.fma(unit, gain[None, :], unit).to(tl.bfloat16).to(tl.float32)
        g = gate.to(tl.bfloat16).to(tl.float32)
        mix = tl.fma(norm, tl.sigmoid(g), mix)
    tl.store(Out + tok[:, None] * 2048 + row[None, :], mix * 0.25)


def project_streams(x, gain, inv, low, proj):
    """Combine the MXFP8 up projection and stream sum without a [tokens,8192] write."""
    if len(x) % 128:
        return reduce_streams(x, gain, inv, proj.up(low))
    q, s = proj.quantize(low.contiguous(), is_sf_swizzled_layout=True)
    y = x.new_empty(len(x), 2048)
    _up_mix[(32, len(x) // 128)](q, s, proj.u, proj.us, x, gain, inv, y,
                                x.stride(0), x.stride(1), num_warps=8)
    return y
