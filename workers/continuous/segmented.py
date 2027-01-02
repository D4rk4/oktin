"""Reusable segmented CUDA recurrence, causal convolution and n-gram history.

Inputs are sequence-major [batch * time, ...]. Slots are distinct device int64
indices; optional device int64 lengths give valid right-padded prefixes. No
model or checkpoint dependencies are imported by this module.
"""
import ctypes
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_native_library = None


def _native_gdn():
    global _native_library
    if _native_library is None:
        path = Path(__file__).with_name("batch_gdn.so")
        if not path.is_file():
            return None
        try:
            lib = ctypes.CDLL(str(path))
            fn = lib.oktin_batch_gdn_segmented
            fn.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 8 + [ctypes.c_void_p]
            fn.restype = ctypes.c_int
        except (OSError, AttributeError) as exc:
            raise RuntimeError(f"cannot load {path}: {exc}") from exc
        _native_library = lib, fn
    return _native_library[1]


@triton.jit
def _conv_step(X, History, Weight, Slots, Out, X_STRIDE: tl.constexpr,
               SLOT_STRIDE: tl.constexpr, WIDTH: tl.constexpr, TAPS: tl.constexpr,
               DILATION: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    mask = col < WIDTH
    slot = tl.load(Slots + row * SLOT_STRIDE)
    length: tl.constexpr = (TAPS - 1) * DILATION
    base = History + slot * length * WIDTH
    current = tl.load(X + row * X_STRIDE + col, mask, 0).to(tl.float32)
    total = tl.full((TILE,), 0, tl.float32)
    for tap in tl.static_range(TAPS):
        if tap == TAPS - 1:
            value = current
        else:
            value = tl.load(base + tap * DILATION * WIDTH + col, mask, 0).to(tl.float32)
        weight = tl.load(Weight + tap * WIDTH + col, mask, 0).to(tl.float32)
        total = total + value * weight
    tl.store(Out + row * WIDTH + col, tl.div_rn(total, 1.0 + libdevice.exp(-total)), mask)
    for i in tl.static_range(length - 1):
        later = tl.load(base + (i + 1) * WIDTH + col, mask, 0)
        tl.store(base + i * WIDTH + col, later, mask)
    tl.store(base + (length - 1) * WIDTH + col, current, mask)


@triton.jit
def _conv_rows(X, Old, Weight, Lengths, Out, X_STRIDE: tl.constexpr,
               LEN_STRIDE: tl.constexpr, TIME: tl.constexpr, WIDTH: tl.constexpr,
               TAPS: tl.constexpr, DILATION: tl.constexpr, TILE: tl.constexpr):
    token = tl.program_id(0)
    seq = token // TIME
    t = token % TIME
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    mask = col < WIDTH
    hist: tl.constexpr = (TAPS - 1) * DILATION
    count = tl.minimum(tl.maximum(tl.load(Lengths + seq * LEN_STRIDE), 0), TIME)
    total = tl.full((TILE,), 0, tl.float32)
    for tap in tl.static_range(TAPS):
        source = t + tap * DILATION - hist
        if source < 0:
            value = tl.load(Old + (seq * hist + hist + source) * WIDTH + col, mask, 0)
        else:
            value = tl.load(X + (seq * TIME + source) * X_STRIDE + col, mask, 0)
        weight = tl.load(Weight + tap * WIDTH + col, mask, 0)
        total = total + value.to(tl.float32) * weight.to(tl.float32)
    result = tl.div_rn(total, 1.0 + libdevice.exp(-total))
    tl.store(Out + token * WIDTH + col, tl.where(t < count, result, 0.0), mask)


@triton.jit
def _commit_conv(X, Old, History, Slots, Lengths, X_STRIDE: tl.constexpr,
                 SLOT_STRIDE: tl.constexpr, LEN_STRIDE: tl.constexpr, TIME: tl.constexpr,
                 WIDTH: tl.constexpr, HIST: tl.constexpr, TILE: tl.constexpr):
    seq = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    mask = col < WIDTH
    slot = tl.load(Slots + seq * SLOT_STRIDE)
    count = tl.minimum(tl.maximum(tl.load(Lengths + seq * LEN_STRIDE), 0), TIME)
    for i in tl.static_range(HIST):
        source = count - HIST + i
        if source < 0:
            value = tl.load(Old + (seq * HIST + HIST + source) * WIDTH + col, mask, 0)
        else:
            value = tl.load(X + (seq * TIME + source) * X_STRIDE + col, mask, 0)
        tl.store(History + (slot * HIST + i) * WIDTH + col, value, mask)


@triton.jit
def _gated_delta(QKV, Decay, Beta, State, Slots, Lengths, Out,
                 SLOT_STRIDE: tl.constexpr, LEN_STRIDE: tl.constexpr,
                 TIME: tl.constexpr, HK: tl.constexpr, HV: tl.constexpr,
                 DK: tl.constexpr, DV: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
                 HAS_LENGTHS: tl.constexpr):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    seq = tl.program_id(2)
    slot = tl.load(Slots + seq * SLOT_STRIDE)
    if HAS_LENGTHS:
        count = tl.minimum(tl.maximum(tl.load(Lengths + seq * LEN_STRIDE), 0), TIME)
    else:
        count = 1
    key_head = head // (HV // HK)
    kcol = tl.arange(0, BK)
    vrow = tile * BV + tl.arange(0, BV)
    key_width: tl.constexpr = HK * DK
    vwidth: tl.constexpr = HV * DV
    qkv_width: tl.constexpr = 2 * key_width + vwidth
    ptr = State + ((slot * HV + head) * DV + vrow[:, None]) * DK + kcol[None, :]
    valid = (vrow[:, None] < DV) & (kcol[None, :] < DK)
    state = tl.load(ptr, valid, 0).to(tl.float32)
    for t in range(TIME):
        token = seq * TIME + t
        if t < count:
            base = QKV + token * qkv_width
            q = tl.load(base + key_head * DK + kcol, kcol < DK, 0).to(tl.float32)
            k = tl.load(base + key_width + key_head * DK + kcol, kcol < DK, 0).to(tl.float32)
            q = q * (tl.rsqrt(tl.sum(q * q, 0) + 1.0e-6) * (DK ** -0.5))
            k = k * tl.rsqrt(tl.sum(k * k, 0) + 1.0e-6)
            v = tl.load(base + 2 * key_width + head * DV + vrow, vrow < DV, 0).to(tl.float32)
            decay = tl.load(Decay + token * HV + head)
            beta = tl.load(Beta + token * HV + head)
            state = state * decay
            prediction = tl.sum(state * k[None, :], 1)
            correction = beta * (v - prediction)
            state = tl.fma(correction[:, None], k[None, :], state)
            y = tl.sum(state * q[None, :], 1)
        else:
            y = tl.full((BV,), 0, tl.float32)
        tl.store(Out + (token * HV + head) * DV + vrow, y, vrow < DV)
    tl.store(ptr, state, valid)


@triton.jit
def _short_gates(A, B, Bias, Rate, Decay, Beta, AS: tl.constexpr, BS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 32)
    a = tl.load(A + row * AS + col).to(tl.float32)
    b = tl.load(B + row * BS + col).to(tl.float32)
    v = a + tl.load(Bias + col)
    soft = tl.where(v > 20., v, libdevice.log1p(libdevice.exp(v)))
    tl.store(Decay + row * 32 + col, libdevice.exp(soft * tl.load(Rate + col)))
    tl.store(Beta + row * 32 + col, tl.div_rn(1., 1. + libdevice.exp(-b)))


@triton.jit
def _lexical_rows(Ids, Old, Lengths, Multipliers, Sizes, Offsets, Rows,
                  ID_STRIDE: tl.constexpr, LEN_STRIDE: tl.constexpr, TIME: tl.constexpr,
                  NGRAM: tl.constexpr, PER_NGRAM: tl.constexpr, EOS: tl.constexpr,
                  HAS_LENGTHS: tl.constexpr):
    token = tl.program_id(0)
    seq = token // TIME
    t = token % TIME
    if HAS_LENGTHS:
        count = tl.minimum(tl.maximum(tl.load(Lengths + seq * LEN_STRIDE), 0), TIME)
    else:
        count = 1
    current = tl.load(Ids + token * ID_STRIDE)
    mixed = tl.load(Multipliers) * current
    visible = tl.full((), True, tl.int1)
    for i in tl.static_range(1, NGRAM):
        prior = t - i
        if prior < 0:
            old = tl.load(Old + seq * (NGRAM - 1) + NGRAM - 1 + prior)
        else:
            old = tl.load(Ids + (seq * TIME + prior) * ID_STRIDE)
        visible = visible & (old != EOS)
        mixed = mixed ^ (tl.load(Multipliers + i) * tl.where(visible, old, EOS))
        for h in tl.static_range(PER_NGRAM):
            column = (i - 1) * PER_NGRAM + h
            size = tl.load(Sizes + column)
            remainder = mixed % size
            remainder = tl.where(remainder < 0, remainder + size, remainder)
            value = remainder + tl.load(Offsets + column)
            tl.store(Rows + token * (NGRAM - 1) * PER_NGRAM + column,
                     tl.where(t < count, value, 0))


@triton.jit
def _commit_prev(Ids, Old, Prev, Slots, Lengths, ID_STRIDE: tl.constexpr,
                 SLOT_STRIDE: tl.constexpr, LEN_STRIDE: tl.constexpr, TIME: tl.constexpr,
                 HIST: tl.constexpr, HAS_LENGTHS: tl.constexpr):
    seq = tl.program_id(0)
    slot = tl.load(Slots + seq * SLOT_STRIDE)
    if HAS_LENGTHS:
        count = tl.minimum(tl.maximum(tl.load(Lengths + seq * LEN_STRIDE), 0), TIME)
    else:
        count = 1
    for i in tl.static_range(HIST):
        source = count - HIST + i
        if source < 0:
            value = tl.load(Old + seq * HIST + HIST + source)
        else:
            value = tl.load(Ids + (seq * TIME + source) * ID_STRIDE)
        tl.store(Prev + slot * HIST + i, value)


def shape(x, slot_ids, lengths):
    if x.ndim < 1:
        raise ValueError("input must have a row dimension")
    if (slot_ids.ndim != 1 or slot_ids.numel() < 1 or slot_ids.dtype != torch.long
            or slot_ids.device != x.device or not x.is_cuda):
        raise ValueError("slot_ids must be CUDA int64 with one entry per sequence")
    batch = slot_ids.numel()
    if x.shape[0] < 1 or x.shape[0] % batch:
        raise ValueError("flattened rows must be divisible by the number of sequences")
    time = x.shape[0] // batch
    if (batch > 65535 or x.shape[0] > 2147483647
            or not 1 <= slot_ids.stride(0) <= 2147483647):
        raise ValueError("batch dimensions exceed CUDA launch limits")
    if lengths is None:
        if time != 1:
            raise ValueError("lengths are required for grouped prefill")
    elif (lengths.ndim != 1 or lengths.numel() != batch or lengths.dtype != torch.long
          or lengths.device != x.device or lengths.stride(0) > 2147483647):
        raise ValueError("lengths must be CUDA int64 with one entry per sequence")
    return batch, time


def conv(x, history, weights, step, slot_ids, lengths, batch, time, fp_fusion=False):
    if x.ndim != 2 or history.ndim != 3 or weights.ndim != 2 or step < 1:
        raise ValueError("invalid batched convolution rank")
    if shape(x, slot_ids, lengths) != (batch, time):
        raise ValueError("invalid batched convolution sequence geometry")
    width = weights.shape[1]
    hist = history.shape[1]
    if (x.shape[1] != width or x.stride(1) != 1 or hist < 1 or not history.is_contiguous()
            or not weights.is_contiguous() or history.shape[2] != width
            or history.device != x.device or weights.device != x.device
            or history.dtype != x.dtype or weights.dtype != x.dtype
            or hist != (weights.shape[0] - 1) * step):
        raise ValueError("invalid batched convolution shape")
    out = torch.empty((len(x), width), device=x.device, dtype=x.dtype)
    if lengths is None:
        _conv_step[(batch, triton.cdiv(width, 256))](
            x, history, weights, slot_ids, out, x.stride(0), slot_ids.stride(0),
            width, weights.shape[0], step, 256, num_warps=4, enable_fp_fusion=fp_fusion)
    else:
        old = history.index_select(0, slot_ids)
        _conv_rows[(batch * time, triton.cdiv(width, 256))](
            x, old, weights, lengths, out, x.stride(0), lengths.stride(0), time,
            width, weights.shape[0], step, 256, num_warps=4, enable_fp_fusion=fp_fusion)
        _commit_conv[(batch, triton.cdiv(width, 256))](
            x, old, history, slot_ids, lengths, x.stride(0), slot_ids.stride(0),
            lengths.stride(0), time, width, hist, 256, num_warps=4)
    return out


def mask_padded(x, lengths, batch, time):
    if lengths is None:
        return x
    mask = (torch.arange(time, device=x.device)[None, :] < lengths.clamp(0, time)[:, None])
    return x.masked_fill(~mask.reshape(batch * time, *([1] * (x.ndim - 1))), 0)


def short_gates(a, b, bias, rate):
    """Apply PR-style FP32 softplus/decay and sigmoid to 32-head rows."""
    if (a.ndim != 2 or a.shape != b.shape or a.shape[1] != 32 or len(a) < 1
            or a.stride(1) != 1 or b.stride(1) != 1 or bias.numel() != 32 or rate.numel() != 32
            or a.device != b.device or a.device != bias.device or a.device != rate.device):
        raise ValueError("invalid 32-head gate tensors")
    decay = torch.empty((len(a), 32), dtype=torch.float32, device=a.device)
    beta = torch.empty_like(decay)
    _short_gates[(len(a),)](a, b, bias, rate, decay, beta,
                             a.stride(0), b.stride(0), num_warps=1, enable_fp_fusion=False)
    return decay, beta


def gated_delta(qkv, decay, beta, state, slot_ids, lengths, batch, time, hk, hv, dk, dv):
    """Run independent per-slot recurrence over valid sequence prefixes."""
    if hk < 1 or hv < 1 or hv % hk or dk < 1 or dv < 1:
        raise ValueError("invalid segmented GDN geometry")
    if shape(qkv, slot_ids, lengths) != (batch, time):
        raise ValueError("invalid segmented GDN sequence geometry")
    width = 2 * hk * dk + hv * dv
    if (qkv.shape != (batch * time, width) or decay.shape != (batch * time, hv)
            or beta.shape != decay.shape or state.ndim != 4 or state.shape[1:] != (hv, dv, dk)
            or not qkv.is_contiguous() or not decay.is_contiguous() or not beta.is_contiguous()
            or not state.is_contiguous() or state.dtype != torch.float32
            or decay.dtype != torch.float32 or beta.dtype != torch.float32):
        raise ValueError("invalid segmented GDN tensor shapes or dtypes")
    if (qkv.device != state.device or decay.device != state.device or beta.device != state.device
            or slot_ids.device != state.device or (lengths is not None and lengths.device != state.device)):
        raise ValueError("segmented GDN tensors must share a device")
    out = qkv.new_empty((batch * time, hv, dv))
    native = _native_gdn()
    supported = (native is not None and dk in (64, 128, 256) and dv % 16 == 0
                 and 1 <= batch <= 65535 and 1 <= hv <= 65535
                 and qkv.dtype == out.dtype == torch.bfloat16 and state.dtype == torch.float32
                 and decay.dtype == beta.dtype == torch.float32
                 and qkv.is_contiguous() and decay.is_contiguous() and beta.is_contiguous())
    if supported:
        rc = native(qkv.data_ptr(), decay.data_ptr(), beta.data_ptr(), state.data_ptr(),
                    slot_ids.data_ptr(), lengths.data_ptr() if lengths is not None else None,
                    out.data_ptr(), batch, time, hk, hv, dk, dv, slot_ids.stride(0),
                    lengths.stride(0) if lengths is not None else 0,
                    torch.cuda.current_stream(qkv.device).cuda_stream)
        if rc:
            raise RuntimeError(f"batched native GDN launch failed ({rc})")
    else:
        _gated_delta[(triton.cdiv(dv, 16), hv, batch)](
            qkv, decay, beta, state, slot_ids, lengths, out, slot_ids.stride(0),
            lengths.stride(0) if lengths is not None else 0, time, hk, hv, dk, dv,
            triton.next_power_of_2(dk), 16, lengths is not None, num_warps=4)
    return out


def lexical_rows(ids, prev, slot_ids, lengths, batch, time, multipliers, sizes, offsets,
                 ngram, heads_per_ngram, eos):
    """Hash independent token histories and commit each valid prefix."""
    if ngram < 2 or heads_per_ngram < 1 or ids.ndim != 1 or ids.dtype != torch.long:
        raise ValueError("invalid lexical input or n-gram geometry")
    if shape(ids, slot_ids, lengths) != (batch, time):
        raise ValueError("invalid lexical sequence geometry")
    heads = (ngram - 1) * heads_per_ngram
    if (prev.ndim != 2 or prev.shape[1] != ngram - 1 or not prev.is_contiguous()
            or multipliers.numel() != ngram or sizes.numel() != heads or offsets.numel() != heads
            or prev.device != ids.device or multipliers.device != ids.device
            or sizes.device != ids.device or offsets.device != ids.device):
        raise ValueError("invalid lexical history or table metadata")
    rows = torch.empty((batch * time, heads), dtype=torch.long, device=ids.device)
    old = prev.index_select(0, slot_ids)
    _lexical_rows[(batch * time,)](ids, old, lengths, multipliers, sizes, offsets, rows,
                                  ids.stride(0), lengths.stride(0) if lengths is not None else 0,
                                  time, ngram, heads_per_ngram, eos, lengths is not None, num_warps=1)
    _commit_prev[(batch,)](ids, old, prev, slot_ids, lengths, ids.stride(0), slot_ids.stride(0),
                          lengths.stride(0) if lengths is not None else 0, time, ngram - 1,
                          lengths is not None, num_warps=1)
    return rows
