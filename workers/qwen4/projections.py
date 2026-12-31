"""Opt-in E4M3 prefill, with the original BF16 weight retained for decode."""
import torch
import torch.nn.functional as F

from numerics import enabled
from weights import project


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
    if (packed is not None and 512 <= len(x) <= 4096 and len(x) % 16 == 0
            and x.is_contiguous() and not torch.cuda.is_current_stream_capturing()):
        return packed.apply(x, weight)
    return project(api, x, weight)
