"""Remove intermediate stores without changing BF16 rounding in bulk prefill."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from gate_math import _gated


def gated_fp8(out, z, gain, eps, silu):
    n = len(out)
    q = out.new_empty(n, 4096, dtype=torch.float8_e4m3fn)
    scales = out.new_empty(32, n, dtype=torch.float32)
    _gated[(n * 4,)](out, z, gain, q, scales, n, z.stride(0), eps, silu)
    return q, scales.T


@triton.jit
def _shared(Routed, Shared, Gate, Out):
    row = tl.program_id(0)
    idx = row * 2048 + tl.program_id(1) * 512 + tl.arange(0, 512)
    routed = tl.load(Routed + idx)
    shared = tl.load(Shared + idx)
    gate = tl.load(Gate + row)
    product = (shared.to(tl.float32) * gate.to(tl.float32)).to(tl.bfloat16)
    tl.store(Out + idx, routed + product)


def add_shared(routed, shared, gate):
    out = torch.empty_like(routed)
    # A fused BF16 multiply-add removes the product's required rounding.
    _shared[(len(out), 4)](routed, shared, gate, out, num_warps=4, enable_fp_fusion=False)
    return out


@triton.jit
def _ple(X, Gated, Source, History, W, Out, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    idx = row * 8192 + col
    acc = tl.full((WIDTH,), 0., tl.float32)
    for tap in tl.static_range(4):
        t = row + tap * 3
        if t < 9:
            x = tl.load(History + t * 8192 + col)
        else:
            x = tl.load(Source + (t - 9) * 8192 + col)
        w = tl.load(W + tap * 8192 + col)
        acc += x.to(tl.float32) * w.to(tl.float32)
    z = tl.div_rn(acc, 1. + libdevice.exp(-acc)).to(tl.bfloat16)
    gated = tl.load(Gated + idx)
    stream = tl.load(X + idx)
    tl.store(Out + idx, stream + (gated + z))


def ple_update(x, gated, source, conv):
    # The nine old rows must all stay live until the last block reads them.
    out = torch.empty_like(x)
    _ple[(len(x), 16)](x, gated, source, conv.history, conv.w, out, 512, num_warps=4)
    conv.history.copy_(source[-9:])
    return out
