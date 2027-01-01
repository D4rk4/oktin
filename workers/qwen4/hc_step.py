"""Bulk Thor HC. Keep the two BF16 boundaries even when the stores disappear."""
from math import gcd

import torch
import triton
import triton.language as tl

from gate_math import _hc_shape, pack_groups


@triton.jit
def _prepare(X, Block, Scale, Weight, Y, Norm, Q, Scales, N, stride, step,
             EPS: tl.constexpr, ADD: tl.constexpr, STREAMS: tl.constexpr,
             WIDTH: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    token = row // STREAMS
    branch = row % STREAMS
    col = tl.arange(0, TILE)
    idx = row * WIDTH + col
    stream = tl.load(X + token * stride + branch * step + col, col < WIDTH, 0.).to(tl.float32)
    gain = tl.load(Weight + branch * WIDTH + col, col < WIDTH, 0.).to(tl.float32)
    if ADD:
        block = tl.load(Block + token * WIDTH + col, col < WIDTH, 0.).to(tl.float32)
        scale = tl.load(Scale + row)
        residual = tl.fma(block, scale, stream).to(tl.bfloat16)
        tl.store(Y + idx, residual, col < WIDTH)
        stream = residual.to(tl.float32)
    inv = tl.rsqrt(tl.sum(stream * stream, 0) * (1.0 / WIDTH) + EPS)
    unit = stream * inv
    normalized = tl.fma(unit, gain, unit).to(tl.bfloat16)
    tl.store(Norm + row, inv)
    data = tl.reshape(normalized.to(tl.float32), (TILE // 128, 128))
    quant, scale = pack_groups(data, TILE // 128)
    group = tl.arange(0, TILE // 128)
    tl.store(Scales + (branch * (WIDTH // 128) + group) * N + token, scale, group < WIDTH // 128)
    # A flat E4M3 store widens the RMS reduction's vector layout from 8 to
    # 16 elements on Thor, changing its reduction tree. Preserve the 2-D groups.
    loc = group[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(Q + row * WIDTH + loc, quant, loc < WIDTH)


@triton.jit
def _reduce(X, Weight, Inv, Gate, Out, stride, step, STREAMS: tl.constexpr, WIDTH: tl.constexpr,
            B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    total = tl.full((B,), 0., tl.float32)
    for branch in tl.static_range(STREAMS):
        r = row * STREAMS + branch
        x = tl.load(X + row * stride + branch * step + col).to(tl.float32)
        gain = tl.load(Weight + branch * WIDTH + col).to(tl.float32)
        unit = x * tl.load(Inv + r)
        value = tl.fma(unit, gain, unit).to(tl.bfloat16).to(tl.float32)
        gate = tl.load(Gate + r * WIDTH + col).to(tl.float32)
        total = tl.fma(value, tl.sigmoid(gate), total)
    tl.store(Out + row * WIDTH + col, total * (1. / STREAMS))


def _layout(x, gain, inv=None):
    n, streams, width = _hc_shape(x)
    if (width % 128 or gain.shape != (streams, width) or not gain.is_contiguous()
            or gain.device != x.device):
        raise ValueError("unexpected HC stream layout")
    if inv is not None and (inv.shape != (n, streams) or inv.dtype != torch.float32
                            or not inv.is_contiguous() or inv.device != x.device):
        raise ValueError("unexpected HC inverse RMS layout")
    return n, streams, width


def prepare(x, gain, eps, block, scale):
    # First-layer embeddings can have a zero stream stride. The next residual
    # is dense and never aliases its input. Only one FP32 inverse per row survives.
    n, streams, width = _layout(x, gain)
    if ((block is None) != (scale is None)
            or block is not None and (block.shape != (n, width) or not block.is_contiguous()
                                      or scale.shape != (n, streams, 1) or not scale.is_contiguous()
                                      or block.dtype != x.dtype or scale.dtype != torch.float32
                                      or block.device != x.device or scale.device != x.device)):
        raise ValueError("unexpected HC update layout")
    y = x.new_empty(x.shape) if block is not None else x
    norm = x.new_empty(n, streams, dtype=torch.float32)
    q = x.new_empty(n, streams * width, dtype=torch.float8_e4m3fn)
    s = x.new_empty(streams * (width // 128), n, dtype=torch.float32)
    _prepare[(streams * n,)](x, block, scale, gain, y, norm, q, s, n, x.stride(0), x.stride(1),
                             eps, block is not None, streams, width, triton.next_power_of_2(width),
                             num_warps=4)
    return y, norm, q, s.T


def reduce_streams(x, gain, inv, gate):
    n, streams, width = _layout(x, gain, inv)
    if (gate.shape != (n, streams * width) or not gate.is_contiguous()
            or gate.dtype != x.dtype or gate.device != x.device):
        raise ValueError("unexpected HC gate layout")
    y = x.new_empty(n, width)
    tile = gcd(width, 512)
    _reduce[(n, width // tile)](x, gain, inv, gate, y, x.stride(0), x.stride(1),
                                streams, width, tile, num_warps=4)
    return y


@triton.jit
def _mx_scales(S, index, col, RANK: tl.constexpr):
    # vLLM swizzles UE8M0 into 128-row tiles of four scales per 128-column panel.
    row = (index // 128) * (((RANK + 127) // 128) * 512) + (index % 32) * 16 + (index // 32 % 4) * 4
    offsets = row[:, None] + (col // 4 * 512 + col % 4)[None, :]
    return tl.load(S + offsets, col[None, :] < RANK // 32, 127)


@triton.jit
def _up_mix(A, AS, B, BS, X, Gain, Inv, Out, Stride, Step,
            STREAMS: tl.constexpr, WIDTH: tl.constexpr, RANK: tl.constexpr):
    # A full 128-row tile uses Thor's native scaled MMA. Smaller tiles can
    # lower to different accumulation and change BF16 gates near a midpoint.
    tok = tl.program_id(1) * 128 + tl.arange(0, 128)
    row = tl.program_id(0) * 64 + tl.arange(0, 64)
    mix = tl.full((128, 64), 0., tl.float32)
    for branch in tl.static_range(STREAMS):
        col = row + branch * WIDTH
        gate = tl.full((128, 64), 0., tl.float32)
        for part in tl.static_range((RANK + 127) // 128):
            k = part * 128 + tl.arange(0, 128)
            d = part * 4 + tl.arange(0, 4)
            xq = tl.load(A + tok[:, None] * RANK + k[None, :], k[None, :] < RANK, 0.)
            w = tl.load(B + col[:, None] * RANK + k[None, :], k[None, :] < RANK, 0.)
            xs = _mx_scales(AS, tok, d, RANK)
            ws = _mx_scales(BS, col, d, RANK)
            gate = tl.dot_scaled(xq, xs, "e4m3", tl.trans(w), ws, "e4m3", gate)
        x = tl.load(X + tok[:, None] * Stride + branch * Step + row[None, :]).to(tl.float32)
        inv = tl.load(Inv + tok * STREAMS + branch)
        gain = tl.load(Gain + col).to(tl.float32)
        unit = x * inv[:, None]
        norm = tl.fma(unit, gain[None, :], unit).to(tl.bfloat16).to(tl.float32)
        g = gate.to(tl.bfloat16).to(tl.float32)
        mix = tl.fma(norm, tl.sigmoid(g), mix)
    tl.store(Out + tok[:, None] * WIDTH + row[None, :], mix * (1. / STREAMS))


def project_streams(x, gain, inv, low, proj):
    """Combine the MXFP8 up projection and stream sum without storing all gates."""
    n, streams, width = _layout(x, gain, inv)
    if (low.ndim != 2 or len(low) != n or not low.size(1) or low.dtype != x.dtype or low.device != x.device
            or proj.u.shape != (streams * width, low.size(1))
            or proj.u.device != x.device or proj.us.device != x.device):
        raise ValueError("unexpected HC up projection layout")
    rank = low.size(1)
    panels = (rank + 127) // 128
    # Keep the unrolled MMA count bounded. The regular up projection also
    # covers partial token tiles and other scale layouts.
    if (n % 128 or rank % 32 or streams * panels > 16 or not proj.u.is_contiguous()
            or proj.us.dtype != torch.uint8 or not proj.us.is_contiguous()
            or proj.us.numel() != streams * width * panels * 4):
        return reduce_streams(x, gain, inv, proj.up(low))
    q, s = proj.quantize(low.contiguous(), is_sf_swizzled_layout=True)
    if (q.shape != low.shape or not q.is_contiguous() or not s.is_contiguous()
            or s.dtype != torch.uint8 or s.numel() != n * panels * 4):
        return reduce_streams(x, gain, inv, proj.up(low))
    y = x.new_empty(n, width)
    _up_mix[(width // 64, n // 128)](q, s, proj.u, proj.us, x, gain, inv, y,
                                    x.stride(0), x.stride(1), streams, width, rank, num_warps=8)
    return y
