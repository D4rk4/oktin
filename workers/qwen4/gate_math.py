"""Pointwise and row reductions for Qwen4, with one BF16 store per boundary.

The caller checks the checkpoint dimensions. The GDN Z projection can be
a strided view. HC block inputs and HC residuals are separate BF16 tensors.
"""
from functools import lru_cache

import torch
import triton
import triton.language as tl


class QuantizedHC:
    """Optional Qwen4Exp Thor projections. This does not quantize GDN or its state."""
    def __init__(self, down, up):
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
        from vllm.utils.deep_gemm import per_block_cast_to_fp8

        if (down.shape not in ((272, 8192), (256, 8192)) or up.shape != (8192, 256)
                or down.dtype != torch.bfloat16 or up.dtype != down.dtype):
            raise ValueError("expected Qwen4 35B hyper-connection weights")
        self.w, self.ws = per_block_cast_to_fp8(down, block_size=[128, 128], use_ue8m0=False)
        self.quantize = mxfp8_e4m3_quantize
        self.u, self.us = self.quantize(up.contiguous(), is_sf_swizzled_layout=True)

    def down(self, x):
        from mjolnir.qwen4exp.skinny_gemm import fp8_config, skinny_fp8_block_mm
        from vllm._custom_ops import cutlass_scaled_mm
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8

        # A speculative block and a single anchor must use the same split-K
        # reduction. On Thor the width-2 plan doubles the number of splits.
        config = fp8_config(*self.w.shape, 1 if len(x) <= 8 else len(x))
        if config:
            return skinny_fp8_block_mm(x, self.w, self.ws, *config)
        q, s = per_token_group_quant_fp8(x, 128, column_major_scales=True, use_ue8m0=False)
        return cutlass_scaled_mm(q, self.w.T, scale_a=s, scale_b=self.ws.T, out_dtype=x.dtype)

    def up(self, x):
        from flashinfer import mm_mxfp8
        from mjolnir.qwen4exp.skinny_gemm import _mxfp8_ll_mm

        q, s = self.quantize(x.contiguous(), is_sf_swizzled_layout=True)
        if len(x) <= 8:
            return _mxfp8_ll_mm(q, self.u, s, self.us)
        if hasattr(torch.ops.vllm, "thor_mm_mxfp8_tactic"):
            return torch.ops.vllm.thor_mm_mxfp8_tactic(q, self.u.T, s, self.us, x.dtype)
        return mm_mxfp8(q, self.u.T, s, self.us, out_dtype=x.dtype, backend="cutlass")


@lru_cache(maxsize=4)
def _chunk_metadata(n, device):
    from vllm.model_executor.layers.mamba.ops.gdn_chunk_cutedsl import prepare_metadata_cutedsl

    lengths = torch.arange(2, dtype=torch.int32, device=device) * n
    indices, offsets = prepare_metadata_cutedsl(lengths, n)
    return lengths, indices, offsets


def cute_chunk(q, k, v, g, beta, *, initial_state, output_final_state):
    """Run one prefill sequence. All layers share device-local length metadata."""
    from vllm.model_executor.layers.mamba.ops.gdn_chunk_cutedsl import chunk_gated_delta_rule_cutedsl

    if len(q) != 1 or not output_final_state:
        raise ValueError("Qwen4 prefill needs a single sequence and the final GDN state")
    lengths, indices, offsets = _chunk_metadata(q.size(1), q.device)
    return chunk_gated_delta_rule_cutedsl(q, k, v, g, beta, initial_state, lengths, indices, offsets)


@triton.jit
def _row_quantize(X, Y, Scale):
    row = tl.program_id(0)
    idx = row * 2048 + tl.arange(0, 2048)
    x = tl.load(X + idx).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 0), 1.e-12) / 448.
    tl.store(Scale + row, scale)
    tl.store(Y + idx, tl.maximum(-448., tl.minimum(448., x / scale)))


class RowFP8:
    """One E4M3 scale per input row and per output channel for bulk QKVZ."""
    @staticmethod
    def pack(x):
        if x.ndim != 2 or x.size(1) != 2048 or x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError("expected contiguous BF16 rows of 2048 features")
        output = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        scale = x.new_empty((len(x), 1), dtype=torch.float32)
        _row_quantize[(len(x),)](x, output, scale)
        return output, scale

    def __init__(self, weight):
        self.weight, self.scale = self.pack(weight)

    def __call__(self, x):
        data, scale = self.pack(x)
        return torch._scaled_mm(data, self.weight.T, scale_a=scale, scale_b=self.scale.T,
                                out_dtype=x.dtype, use_fast_accum=True)


@triton.jit
def _route(X, Weights, Indices, stride, RENORM: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 256)
    scores = tl.load(X + row * stride + col).to(tl.float32)
    # Resolve ties using the lower expert ID, even at the 8/9 boundary.
    peak = tl.max(scores, 0)
    if not RENORM:
        denom = tl.sum(tl.exp(scores - peak), 0)
    slot = tl.arange(0, 8)
    selected = tl.full((8,), 0., tl.float32)
    for i in tl.static_range(8):
        value, expert = tl.max(scores, 0, return_indices=True, return_indices_tie_break_left=True)
        selected = tl.where(slot == i, value, selected)
        tl.store(Indices + row * 8 + i, expert)
        scores = tl.where(col == expert, -float('inf'), scores)
    mass = tl.exp(selected - peak)
    if RENORM:
        denom = tl.sum(mass, 0)
    tl.store(Weights + row * 8 + slot, mass / denom)


def route(logits, renorm):
    weights = logits.new_empty((len(logits), 8), dtype=torch.float32)
    ids = torch.empty_like(weights, dtype=torch.int32)
    _route[(len(logits),)](logits, weights, ids, logits.stride(0), renorm, num_warps=1)
    return weights, ids


@triton.jit
def _rms(X, W, Out, EPS: tl.constexpr, STREAMS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 2048)
    idx = row * 2048 + col
    x = tl.load(X + idx).to(tl.float32)
    w = tl.load(W + row % STREAMS * 2048 + col).to(tl.float32)
    unit = x * tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 2048) + EPS)
    tl.store(Out + idx, tl.fma(unit, w, unit))


def stream_rms(x, weight, eps):
    y = torch.empty_like(x)
    _rms[(len(x) * x.size(1),)](x, weight, y, eps, x.size(1), num_warps=4)
    return y


@triton.jit
def _activate(Down, Low, Scale, stride):
    row = tl.program_id(0)
    j = tl.arange(0, 256)
    i = tl.arange(0, 4)
    src = Down + row * stride
    z = tl.load(src + j).to(tl.float32) * 0.25
    inject = tl.load(src + 256 + i).to(tl.float32) * 0.25
    tl.store(Low + 256 * row + j, z * tl.sigmoid(z))
    tl.store(Scale + 4 * row + i, 2. * tl.sigmoid(inject))


def activate(down):
    low = down.new_empty((len(down), 256))
    scale = down.new_empty((len(down), 4, 1), dtype=torch.float32)
    _activate[(len(down),)](down, low, scale, down.stride(0), num_warps=1)
    return low, scale


@triton.jit
def _mix(Streams, Gates, Out, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0., tl.float32)
    for branch in tl.static_range(4):
        i = (token * 4 + branch) * 2048 + col
        stream = tl.load(Streams + i).to(tl.float32)
        scale = tl.sigmoid(tl.load(Gates + i).to(tl.float32))
        total = tl.fma(stream, scale, total)
    tl.store(Out + token * 2048 + col, total * 0.25)


def mix(streams, gate):
    y = streams.new_empty((len(streams), 2048))
    _mix[(len(y), 4)](streams, gate, y, 512, num_warps=4)
    return y


@triton.jit
def _combine(X, Block, Scale, Out, STREAMS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * 512 + tl.arange(0, 512)
    idx = row * 2048 + col
    scale = tl.load(Scale + row)
    y = tl.load(Block + row // STREAMS * 2048 + col).to(tl.float32)
    x = tl.load(X + idx).to(tl.float32)
    tl.store(Out + idx, tl.fma(y, scale, x))


def combine(x, block, scale):
    y = torch.empty_like(x)
    _combine[(len(x) * x.size(1), 4)](x, block, scale.contiguous(), y, x.size(1))
    return y


@triton.jit
def pack_groups(data, GROUPS: tl.constexpr):
    # Reproduce vLLM's two separately rounded divisions after the BF16 boundary.
    peak = tl.maximum(tl.max(tl.abs(data), 1), 1.e-10)
    scale = tl.div_rn(peak, tl.full((GROUPS,), 448., tl.float32))
    quant = data * tl.div_rn(tl.full((GROUPS,), 1., tl.float32), scale)[:, None]
    return tl.clamp(quant, -448., 448.), scale


@triton.jit
def _gated(Out, Z, W, Y, Scale, N, stride, eps, SILU: tl.constexpr):
    head = tl.program_id(0) * 8 + tl.arange(0, 8)
    col = tl.arange(0, 128)
    idx = head[:, None] * 128 + col[None, :]
    x = tl.load(Out + idx).to(tl.float32)
    z = tl.load(Z + (head // 32 * stride + head % 32 * 128)[:, None] + col[None, :]).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(x * x, 1) * (1.0 / 128) + eps)
    weighted = (x * inv[:, None]) * w[None, :]
    if SILU:
        weighted *= z
    value = weighted * tl.sigmoid(z)
    if Scale is None:
        tl.store(Y + idx, value)
    else:
        q, s = pack_groups(value.to(tl.bfloat16).to(tl.float32), 8)
        tl.store(Scale + (head % 32) * N + head // 32, s)
        tl.store(Y + tl.program_id(0) * 1024 + tl.arange(0, 1024), tl.reshape(q, (1024,)))


def norm_gate(out, z, gain, eps, silu):
    y = out.new_empty((len(out), 4096))
    _gated[(len(out) * 4,)](out, z, gain, y, None, len(out), z.stride(0), eps, silu)
    return y


@triton.jit
def _swiglu(Both, Out, WIDTH: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    off = 2 * WIDTH * row + col
    a = tl.load(Both + off).to(tl.float32)
    b = tl.load(Both + off + WIDTH).to(tl.float32)
    tl.store(Out + WIDTH * row + col, a * tl.sigmoid(a) * b)


def swiglu(both):
    h = both.size(1) // 2
    y = both.new_empty((len(both), h))
    tile = 512 if h % 512 == 0 else 128
    _swiglu[(len(both), h // tile)](both, y, h, tile)
    return y
