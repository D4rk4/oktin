"""Short DFlash2 kernels on Thor. All outputs feed draft proposals only."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _rms(X, Weight, Y, eps):
    col = tl.arange(0, 2048)
    idx = tl.program_id(0) * 2048 + col
    x = tl.load(X + idx).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 2048) + eps)
    tl.store(Y + idx, x * scale * tl.load(Weight + col).to(tl.float32))


def rms(x, weight, eps):
    y = torch.empty_like(x)
    _rms[(8,)](x, weight, y, eps, num_warps=4)
    return y


@triton.jit
def _taps(X, Base, Delta, Skip, Y, GROUP: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * 256 + tl.arange(0, 256)
    idx = row * 2048 + col
    # The second pair of filters maps the block output back to the residual.
    pair: tl.constexpr = 2 if Skip is not None else 0
    base = Base + pair * 2048 + col
    delta = Delta + (row * 4 + pair) * (2048 // GROUP) + col // GROUP
    b0 = tl.load(base).to(tl.float32)
    b1 = tl.load(base + 2048).to(tl.float32)
    w0 = (b0 + tl.load(delta).to(tl.float32)).to(tl.bfloat16)
    w1 = (b1 + tl.load(delta + 2048 // GROUP).to(tl.float32)).to(tl.bfloat16)
    current = tl.load(X + idx)
    previous = tl.load(X + idx - 2048, row > 0, 0.)
    # Round additions and both products independently, like the eager path.
    a = (current.to(tl.float32) * w0.to(tl.float32)).to(tl.bfloat16)
    b = (previous.to(tl.float32) * w1.to(tl.float32)).to(tl.bfloat16)
    out = (a.to(tl.float32) + b.to(tl.float32)).to(tl.bfloat16)
    if Skip is not None:
        out = (out.to(tl.float32) + tl.load(Skip + idx).to(tl.float32)).to(tl.bfloat16)
    tl.store(Y + idx, out)


def taps(x, base, delta, skip=None):
    out = torch.empty_like(x)
    # FMA contraction would skip an intermediate BF16 product rounding.
    _taps[(8, 8)](x, base, delta, skip, out, base.size(-1), num_warps=2, enable_fp_fusion=False)
    return out


@triton.jit
def _swiglu(Both, Out, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * 256 + tl.arange(0, 256)
    idx = row * (2 * WIDTH) + col
    gate = tl.load(Both + idx).to(tl.float32)
    up = tl.load(Both + idx + WIDTH).to(tl.float32)
    act = tl.div_rn(gate, 1. + libdevice.exp(-gate)).to(tl.bfloat16)
    tl.store(Out + row * WIDTH + col, act.to(tl.float32) * up)


def swiglu(both):
    width = both.size(1) // 2
    out = both.new_empty((8, width))
    _swiglu[(8, width // 256)](both, out, width, num_warps=2)
    return out


def layer(block, x, context, rows, view, angles, mask):
    conv = block.attn_conv
    u = rms(x, block.input_norm, block.eps)
    delta = F.linear(u, conv.proj)
    y = block.attention(taps(u, conv.base, delta), context, rows, view, angles, mask)
    x = taps(y, conv.base, delta, x)
    conv = block.mlp_conv
    u = rms(x, block.post_norm, block.eps)
    delta = F.linear(u, conv.proj)
    both = block.linear(taps(u, conv.base, delta), block.up)
    y = block.linear(swiglu(both), block.down)
    return taps(y, conv.base, delta, x)


@triton.jit
def _walk(Scores, Ids, Out, Confidence):
    cols = tl.arange(0, 16)
    previous = tl.full((), 0, tl.int32)
    for row in tl.static_range(7):
        logits = tl.load(Scores + row * 256 + previous * 16 + cols)
        best = tl.argmax(logits, 0, tie_break_left=True)
        peak = tl.max(logits, 0)
        prob = 1.0 / tl.sum(tl.exp(logits - peak), 0)
        tl.store(Out + row, tl.load(Ids + row * 16 + best))
        tl.store(Confidence + row, prob)
        previous = best


def walk(scores, ids):
    tokens = ids.new_empty((7,))
    confidence = scores.new_empty((7,))
    _walk[(1,)](scores, ids, tokens, confidence, num_warps=1)
    return tokens, confidence
