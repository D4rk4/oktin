"""Pointwise and row reductions for Qwen4, with one BF16 store per boundary.

The caller checks the checkpoint dimensions. The GDN Z projection can be
a strided view. HC block inputs and HC residuals are separate BF16 tensors.
"""
from functools import lru_cache
from math import gcd

import torch
import triton
import triton.language as tl


class QuantizedHC:
    """Optional Qwen4Exp Thor projections. This does not quantize GDN or its state."""
    @staticmethod
    def supports(down, up, streams=1):
        # The final mixer has no injection. Otherwise the stream coefficients
        # occupy one padded 16-row panel after the MXFP8 rank.
        if (down.ndim != 2 or up.ndim != 2 or not 1 <= streams <= 16
                or down.dtype != torch.bfloat16 or up.dtype != down.dtype or down.device != up.device):
            return False
        width, rank = up.shape
        return (width > 0 and width % (128 * streams) == 0 and rank > 0 and rank % 32 == 0
                and down.size(1) == width and len(down) in (rank, rank + 16))

    def __init__(self, down, up):
        if not self.supports(down, up):
            raise ValueError("expected aligned BF16 hyper-connection weights")

        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
        from vllm.utils.deep_gemm import per_block_cast_to_fp8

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
        from mjolnir.qwen4exp.skinny_gemm import MXFP8_LL_TACTIC, _mxfp8_ll_mm

        q, s = self.quantize(x.contiguous(), is_sf_swizzled_layout=True)
        if len(x) <= 8 and tuple(self.u.shape) in MXFP8_LL_TACTIC:
            return _mxfp8_ll_mm(q, self.u, s, self.us)
        if hasattr(torch.ops.vllm, "thor_mm_mxfp8_tactic"):
            return torch.ops.vllm.thor_mm_mxfp8_tactic(q, self.u.T, s, self.us, x.dtype)
        return mm_mxfp8(q, self.u.T, s, self.us, out_dtype=x.dtype, backend="cutlass")


@lru_cache(maxsize=4)
def _chunk_metadata(n, device, count=1):
    from vllm.model_executor.layers.mamba.ops.gdn_chunk_cutedsl import prepare_metadata_cutedsl

    lengths = torch.arange(count + 1, dtype=torch.int32, device=device) * n
    indices, offsets = prepare_metadata_cutedsl(lengths, n * count)
    return lengths, indices, offsets


def cute_chunk(q, k, v, g, beta, *, initial_state, output_final_state):
    """Run equal-length prefill sequences packed along the time axis."""
    from vllm.model_executor.layers.mamba.ops.gdn_chunk_cutedsl import chunk_gated_delta_rule_cutedsl

    count = len(initial_state)
    if len(q) != 1 or not output_final_state or not count or q.size(1) % count:
        raise ValueError("Qwen4 prefill needs packed equal-length sequences and final GDN states")
    lengths, indices, offsets = _chunk_metadata(q.size(1) // count, q.device, count)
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
def _route(X, Weights, Indices, stride, RENORM: tl.constexpr, E: tl.constexpr,
           K: tl.constexpr, COLS: tl.constexpr, SLOTS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, COLS)
    scores = tl.load(X + row * stride + col, col < E, -float('inf')).to(tl.float32)
    # Resolve ties using the lower expert ID, including ties at the cutoff.
    peak = tl.max(scores, 0)
    if not RENORM:
        denom = tl.sum(tl.exp(scores - peak), 0)
    slot = tl.arange(0, SLOTS)
    selected = tl.full((SLOTS,), -float('inf'), tl.float32)
    for i in tl.static_range(K):
        value, expert = tl.max(scores, 0, return_indices=True, return_indices_tie_break_left=True)
        selected = tl.where(slot == i, value, selected)
        tl.store(Indices + row * K + i, expert)
        scores = tl.where(col == expert, -float('inf'), scores)
    mass = tl.exp(selected - peak)
    if RENORM:
        denom = tl.sum(mass, 0)
    tl.store(Weights + row * K + slot, mass / denom, slot < K)


def route(logits, renorm, k=8):
    if logits.ndim != 2 or logits.stride(1) != 1 or not 1 <= k <= min(32, logits.size(1)):
        raise ValueError("invalid MoE router shape")
    experts = logits.size(1)
    weights = logits.new_empty((len(logits), k), dtype=torch.float32)
    ids = torch.empty_like(weights, dtype=torch.int32)
    _route[(len(logits),)](logits, weights, ids, logits.stride(0), renorm, experts, k,
                           triton.next_power_of_2(experts), triton.next_power_of_2(k),
                           num_warps=1 if experts <= 512 else 4)
    return weights, ids


def _hc_shape(x):
    if (x.ndim != 3 or not len(x) or x.stride(-1) != 1 or x.dtype != torch.bfloat16
            or not 1 <= x.size(1) <= 16 or not 1 <= x.size(2) <= 32768):
        raise ValueError("unexpected HC stream layout")
    return x.shape


@triton.jit
def _rms(X, W, Out, EPS: tl.constexpr, STREAMS: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, TILE)
    idx = row * WIDTH + col
    x = tl.load(X + idx, col < WIDTH, 0.).to(tl.float32)
    w = tl.load(W + row % STREAMS * WIDTH + col, col < WIDTH, 0.).to(tl.float32)
    unit = x * tl.rsqrt(tl.sum(x * x, 0) * (1.0 / WIDTH) + EPS)
    tl.store(Out + idx, tl.fma(unit, w, unit), col < WIDTH)


def stream_rms(x, weight, eps):
    n, streams, width = _hc_shape(x)
    if (weight.shape != (streams, width) or weight.device != x.device
            or not weight.is_contiguous() or not x.is_contiguous()):
        raise ValueError("unexpected HC normalization layout")
    y = torch.empty_like(x)
    _rms[(n * streams,)](x, weight, y, eps, streams, width, triton.next_power_of_2(width), num_warps=4)
    return y


@triton.jit
def _activate(Down, Low, Scale, stride, RANK: tl.constexpr, STREAMS: tl.constexpr,
              TILE: tl.constexpr, BRANCHES: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, TILE)
    i = tl.arange(0, BRANCHES)
    src = Down + row * stride
    z = tl.load(src + j, j < RANK, 0.).to(tl.float32) * (1. / STREAMS)
    inject = tl.load(src + RANK + i, i < STREAMS, 0.).to(tl.float32) * (1. / STREAMS)
    tl.store(Low + RANK * row + j, z * tl.sigmoid(z), j < RANK)
    tl.store(Scale + STREAMS * row + i, 2. * tl.sigmoid(inject), i < STREAMS)


def activate(down, streams=4):
    # The caller slices out any GEMM padding, preserving the original row stride.
    if (down.ndim != 2 or down.stride(1) != 1 or down.dtype != torch.bfloat16
            or not 1 <= streams <= 16 or down.size(1) <= streams):
        raise ValueError("unexpected HC down projection layout")
    rank = down.size(1) - streams
    low = down.new_empty((len(down), rank))
    scale = down.new_empty((len(down), streams, 1), dtype=torch.float32)
    _activate[(len(down),)](down, low, scale, down.stride(0), rank, streams,
                            triton.next_power_of_2(rank), triton.next_power_of_2(streams), num_warps=1)
    return low, scale


@triton.jit
def _mix(Streams, Gates, Out, STREAMS: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0., tl.float32)
    for branch in tl.static_range(STREAMS):
        i = (token * STREAMS + branch) * WIDTH + col
        stream = tl.load(Streams + i).to(tl.float32)
        scale = tl.sigmoid(tl.load(Gates + i).to(tl.float32))
        total = tl.fma(stream, scale, total)
    tl.store(Out + token * WIDTH + col, total * (1. / STREAMS))


def mix(streams, gate):
    n, count, width = _hc_shape(streams)
    if (gate.shape != (n, count * width) or gate.device != streams.device or gate.dtype != streams.dtype
            or not streams.is_contiguous() or not gate.is_contiguous()):
        raise ValueError("unexpected HC mix layout")
    y = streams.new_empty((n, width))
    tile = gcd(width, 512)
    _mix[(n, width // tile)](streams, gate, y, count, width, tile, num_warps=4)
    return y


@triton.jit
def _combine(X, Block, Scale, Out, Shared, Gate, STREAMS: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    idx = row * WIDTH + col
    scale = tl.load(Scale + row)
    offset = row // STREAMS * WIDTH + col
    y = tl.load(Block + offset).to(tl.float32)
    if Shared is not None:
        gate = tl.sigmoid(tl.load(Gate + row // STREAMS).to(tl.float32))
        y += tl.load(Shared + offset).to(tl.float32) * gate
    x = tl.load(X + idx).to(tl.float32)
    tl.store(Out + idx, tl.fma(y, scale, x))


def combine(x, block, scale, shared=None, gate=None):
    n, streams, width = _hc_shape(x)
    if (block.shape != (n, width) or scale.shape != (n, streams, 1)
            or block.device != x.device or scale.device != x.device
            or block.dtype != x.dtype or scale.dtype != torch.float32
            or not x.is_contiguous() or not block.is_contiguous()):
        raise ValueError("unexpected HC update layout")
    y = torch.empty_like(x)
    tile = gcd(width, 512)
    if shared is not None or gate is not None:
        if (shared is None or gate is None or shared.shape != block.shape or gate.shape != (n, 1)
                or shared.device != x.device or gate.device != x.device
                or shared.dtype != x.dtype or gate.dtype != x.dtype
                or not shared.is_contiguous() or not gate.is_contiguous()):
            raise ValueError("unexpected HC shared expert layout")
    _combine[(n * streams, width // tile)](
        x, block, scale.contiguous(), y, shared, gate, streams, width, tile)
    return y


@triton.jit
def pack_groups(data, GROUPS: tl.constexpr):
    # Reproduce vLLM's two separately rounded divisions after the BF16 boundary.
    peak = tl.maximum(tl.max(tl.abs(data), 1), 1.e-10)
    scale = tl.div_rn(peak, tl.full((GROUPS,), 448., tl.float32))
    quant = data * tl.div_rn(tl.full((GROUPS,), 1., tl.float32), scale)[:, None]
    return tl.clamp(quant, -448., 448.), scale


@triton.jit
def _gated(Out, Z, W, Y, Scale, N, stride, eps, SILU: tl.constexpr, HEADS: tl.constexpr):
    head = tl.program_id(0) * 8 + tl.arange(0, 8)
    col = tl.arange(0, 128)
    idx = head[:, None] * 128 + col[None, :]
    x = tl.load(Out + idx).to(tl.float32)
    row = head // HEADS
    gate = row * stride + head % HEADS * 128
    z = tl.load(Z + gate[:, None] + col[None, :]).to(tl.float32)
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
        tl.store(Scale + (head % HEADS) * N + row, s)
        tl.store(Y + tl.program_id(0) * 1024 + tl.arange(0, 1024), tl.reshape(q, (1024,)))


def norm_gate(out, z, gain, eps, silu, *, pack=False):
    n, heads, dim = out.shape
    if (dim != 128 or heads % 8 or z.shape != (n, heads * dim) or gain.shape != (dim,)
            or not out.is_contiguous() or z.stride(1) != 1 or not gain.is_contiguous()):
        raise ValueError("invalid gated GDN layout")
    y = out.new_empty(n, heads * dim, dtype=torch.float8_e4m3fn if pack else out.dtype)
    scales = out.new_empty(heads, n, dtype=torch.float32) if pack else None
    _gated[(n * heads // 8,)](out, z, gain, y, scales, n, z.stride(0), eps, silu, heads)
    return (y, scales.T) if pack else y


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
