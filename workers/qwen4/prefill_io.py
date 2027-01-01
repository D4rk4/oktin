"""Remove intermediate stores without changing BF16 rounding in bulk prefill."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from gate_math import norm_gate


def gated_fp8(out, z, gain, eps, silu):
    return norm_gate(out, z, gain, eps, silu, pack=True)


@triton.jit
def _shared(Routed, Shared, Gate, Out, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    idx = row * WIDTH + tl.program_id(1) * 512 + tl.arange(0, 512)
    routed = tl.load(Routed + idx)
    shared = tl.load(Shared + idx)
    gate = tl.load(Gate + row)
    product = (shared.to(tl.float32) * gate.to(tl.float32)).to(tl.bfloat16)
    tl.store(Out + idx, routed + product)


def add_shared(routed, shared, gate):
    if routed.shape != shared.shape or routed.size(1) % 512 or gate.shape != (len(routed), 1):
        raise ValueError("invalid shared expert layout")
    out = torch.empty_like(routed)
    # A fused BF16 multiply-add removes the product's required rounding.
    _shared[(len(out), out.size(1) // 512)](routed, shared, gate, out, out.size(1),
                                           num_warps=4, enable_fp_fusion=False)
    return out


@triton.jit
def _ple(X, Gated, Source, History, W, Out, WIDTH: tl.constexpr, ROW: tl.constexpr,
         ROUND_SUM: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    idx = row * ROW + col
    acc = tl.full((WIDTH,), 0., tl.float32)
    for tap in tl.static_range(4):
        t = row + tap * 3
        if t < 9:
            x = tl.load(History + t * ROW + col)
        else:
            x = tl.load(Source + (t - 9) * ROW + col)
        w = tl.load(W + tap * ROW + col)
        acc += x.to(tl.float32) * w.to(tl.float32)
    if ROUND_SUM:
        acc = acc.to(tl.bfloat16).to(tl.float32)
        z = (acc * tl.sigmoid(acc)).to(tl.bfloat16)
    else:
        z = tl.div_rn(acc, 1. + libdevice.exp(-acc)).to(tl.bfloat16)
    gated = tl.load(Gated + idx)
    stream = tl.load(X + idx)
    tl.store(Out + idx, stream + (gated + z))


def ple_update(x, gated, source, conv):
    # The nine old rows must all stay live until the last block reads them.
    out = torch.empty_like(x)
    width = source.size(1)
    if (width % 512 or x.numel() != source.numel() or gated.shape != x.shape
            or conv.history.shape != (9, width) or conv.w.shape != (4, width) or len(x) < 9):
        raise ValueError("invalid PLE convolution layout")
    rounded = getattr(conv, "round_ple_sum", False) and source.dtype == torch.bfloat16
    _ple[(len(x), width // 512)](x, gated, source, conv.history, conv.w, out, 512, width,
                                 rounded, num_warps=4)
    conv.history.copy_(source[-9:])
    return out
