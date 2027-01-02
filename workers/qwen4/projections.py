"""Optional E4M3 projections for Qwen4 and fixed-size HC panels."""
import torch
import torch.nn.functional as F

from numerics import enabled
from weights import project


def prompt_linear(x, weight, lengths, minimum=1):
    """Keep the serial BF16 reduction geometry for each live prompt."""
    width = max(lengths)
    parts = []
    for row, n in zip(x.split(width), lengths, strict=True):
        live = row[:n]
        if n < minimum:
            live = F.pad(live, (0, 0, 0, minimum - n))
        parts.append(F.linear(live, weight)[:n])
        if n < width:
            parts.append(x.new_zeros((width - n, len(weight))))
    return torch.cat(parts)


def fixed_panel(x, weight):
    """Same 128-row GEMM and FP32 accumulator for each HC prefill panel."""
    n = len(x)
    pad = -n % 128
    if pad:
        x = F.pad(x, (0, 0, 0, pad))
    out = x.new_empty(len(x), len(weight))
    for start in range(0, n, 128):
        panel = slice(start, start + 128)
        out[panel].copy_(torch.mm(x[panel], weight.T, out_dtype=torch.float32))
    return out[:n]


def _quantize(x):
    scale = x.abs().amax().float().clamp_min(1e-12) / 448
    return (x.float() / scale).clamp_(-448, 448).to(torch.float8_e4m3fn), scale


class BlockFP8:
    """Qwen4Exp side projections. Pack once and reuse for prefill and decode."""
    def __init__(self, weight):
        if (weight.ndim != 2 or weight.dtype != torch.bfloat16
                or weight.size(0) % 128 or weight.size(1) % 128):
            raise ValueError("block FP8 requires a BF16 matrix aligned to 128 x 128")
        from vllm._custom_ops import cutlass_scaled_mm
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
        from vllm.utils.deep_gemm import per_block_cast_to_fp8

        w, scales = per_block_cast_to_fp8(weight, block_size=[128, 128], use_ue8m0=False)
        self.weight, self.scales = w.T, scales.T
        self.quantize = per_token_group_quant_fp8
        self.mm = cutlass_scaled_mm

    def __call__(self, x):
        if x.ndim != 2 or x.dtype != torch.bfloat16 or x.size(1) != self.weight.size(0):
            raise ValueError("unexpected block FP8 activation shape or dtype")
        q, scales = self.quantize(x.contiguous(), 128, column_major_scales=True, use_ue8m0=False)
        return self.from_packed(q, scales)

    def from_packed(self, q, scales):
        return self.mm(q, self.weight, scale_a=scales, scale_b=self.scales, out_dtype=torch.bfloat16)


class CheckedFP8:
    @classmethod
    def prepare(cls, api, weight):
        if not enabled("OKTIN_Q4_FP8_OUT"):
            return None
        if (api.bulk and weight.shape == (2048, 4096) and weight.dtype == torch.bfloat16
                and weight.is_cuda and hasattr(torch, "_scaled_mm")):
            return cls(weight)
        return None

    def __init__(self, weight):
        self.packed, self.scale = _quantize(weight)

    @staticmethod
    def accept(reference, estimate):
        # Check each sampled row independently. A large row must not hide a
        # complete loss of a small row. NaNs and infinities reject the block.
        reference = reference.float()
        # Normalize before squaring to avoid overflow and underflow even
        # for extreme finite BF16 values. Zero rows require exact zeros.
        peak = reference.abs().amax(-1, keepdim=True)
        scale = torch.where(peak == 0, 1., peak)
        target = reference / scale
        error = (estimate.float() / scale - target).square().sum(-1)
        limit = (0.05 ** 2) * target.square().sum(-1)
        accepted = torch.where(peak.squeeze(-1) == 0, (estimate == 0).all(-1), error <= limit)
        return bool(accepted.all())

    def apply(self, x, weight):
        data, scale = _quantize(x)
        result = torch._scaled_mm(data, self.packed.T, scale_a=scale, scale_b=self.scale,
                                  out_dtype=torch.bfloat16, use_fast_accum=False)
        # One host decision per bulk projection, never entered during decode.
        # This sample is a guardrail, not an error bound on unsampled rows.
        stride = len(x) // 8
        if self.accept(F.linear(x[::stride], weight), result[::stride]):
            return result
        return F.linear(x, weight)


def output_projection(api, x, weight, packed):
    if isinstance(packed, BlockFP8):
        return packed(x)
    if (packed is not None and 512 <= len(x) <= 4096 and len(x) % 16 == 0
            and x.is_contiguous() and not torch.cuda.is_current_stream_capturing()):
        return packed.apply(x, weight)
    return project(api, x, weight)
