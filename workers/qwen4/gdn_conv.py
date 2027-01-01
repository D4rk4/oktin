"""Four-tap GDN convolution with a BF16 product and an FP32 running sum."""
import torch
import triton
import triton.language as tl


@triton.jit
def _sample(X, History, row, col, stride, width, n):
    old = tl.load(History + (row + 3) * width + col, row < 0, 0.)
    new = tl.load(X + row * stride + col, (row >= 0) & (row < n), 0.)
    return tl.where(row < 0, old, new)


@triton.jit
def _conv(X, History, W, Out, n, stride, width, ROWS: tl.constexpr):
    col = tl.program_id(0) * 256 + tl.arange(0, 256)
    first = tl.program_id(1) * ROWS
    w0 = tl.load(W + col)
    w1 = tl.load(W + width + col)
    w2 = tl.load(W + 2 * width + col)
    w3 = tl.load(W + 3 * width + col)
    a = _sample(X, History, first - 3, col, stride, width, n)
    b = _sample(X, History, first - 2, col, stride, width, n)
    c = _sample(X, History, first - 1, col, stride, width, n)
    for i in tl.static_range(ROWS):
        row = first + i
        d = tl.load(X + row * stride + col, row < n, 0.)
        # Like vLLM causal_conv1d, round each product before widening.
        acc = (a * w0).to(tl.float32)
        acc += (b * w1).to(tl.float32)
        acc += (c * w2).to(tl.float32)
        acc += (d * w3).to(tl.float32)
        tl.store(Out + row * width + col, acc / (1 + tl.exp(-acc)), row < n)
        a, b, c = b, c, d


def conv4(x, history, w):
    n, width = x.shape
    rows = 1 if n < 4 else 4
    out = torch.empty((n, width), device=x.device, dtype=x.dtype)
    _conv[(width // 256, triton.cdiv(n, rows))](x, history, w, out, n, x.stride(0), width, rows)
    return out
