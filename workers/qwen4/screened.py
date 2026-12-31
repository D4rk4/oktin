"""Optional target argmax screening with the DFlash2 INT8 vocabulary table."""
import torch

from numerics import enabled
from weights import project


def quantize_rows(x):
    values = x.float()
    scales = values.abs().amax(1).clamp_min(1e-8) / 127
    return (values / scales[:, None]).round().clamp_(-127, 127).to(torch.int8).contiguous(), scales


def _norms(x, q, scales):
    values = x.float()
    norm = torch.linalg.vector_norm(values, dim=1)
    residual = torch.linalg.vector_norm(values - q.float() * scales[:, None], dim=1)
    # Outside the range used for the absolute roundoff guard, force a full check.
    return norm.masked_fill(norm > 1e6, torch.inf), residual


def pack_head(head, bounds=None):
    # Bound temporary storage even for untied vocabulary projections.
    packed = head.new_empty(head.shape, dtype=torch.int8)
    scales = head.new_empty(len(head), dtype=torch.float32)
    for start in range(0, len(head), 4096):
        part = slice(start, start + 4096)
        q, s = quantize_rows(head[part])
        packed[part], scales[part] = q, s
        if bounds is not None:
            norms = torch.stack(_norms(head[part], q, s))
            bounds[:, start // 16:(start + len(q)) // 16] = norms.view(2, -1, 16).amax(-1)
    return packed, scales


def int8_scores(api, x, sx, table):
    packed, scales = table
    scores = x.new_empty((len(x), len(packed)), dtype=torch.bfloat16)
    ptrs = x.data_ptr(), sx.data_ptr(), packed.data_ptr(), scales.data_ptr(), scores.data_ptr()
    rc = api.oktin_q4_draft_scores(*ptrs, len(x), len(packed), torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"CUDA vocabulary screening failed ({rc})")
    return scores


def _tile_mask(scores, inputs, head, input_norms, bounds):
    # With X=||x|| and E=||x-xq|| (likewise W,R), Cauchy-Schwarz gives
    # |x.w - xq.wq| <= E W + (X + E) R. Use the worst row in each 16-row
    # tile. s + .01 |s| is monotone, so the same bound holds for tile maxima.
    x, e = (v[:, None] for v in input_norms)
    w, r = bounds
    peak = scores.view(len(scores), -1, 16).amax(-1).float()
    # Each warp accumulates 128 products, then 16 partial sums are combined.
    # Even 2048 serial FP32 additions at one ulp per step cost < 2.5e-4 X W.
    # Allow 1e-3 X W for the two reductions and dequantization, 2% norm
    # slack, and 0.5% for each BF16 rounding (unit roundoff 2^-8). The floor
    # covers underflow in squared norms when the other norm is at most 1e6.
    radius = 1.02 * ((e + 0.001 * x) * w + (x + e) * r) + 0.01 * peak.abs() + 1e-8
    # Recompute one candidate per token so its lower bound incurs no INT8
    # error. It need not be the winner. The final choice always uses the GEMM.
    ids = scores.argmax(1)
    candidate = (inputs.float() * head.index_select(0, ids).float()).sum(1, keepdim=True)
    weight_norm = w.index_select(0, ids // 16)[:, None]
    best_lower = candidate - 0.001 * x * weight_norm - 0.005 * candidate.abs() - 1e-8
    # Skip only if every token excludes the tile. Preserve ties and NaNs.
    return ~((peak + radius) < best_lower).all(0)


class ScreenedHead:
    @classmethod
    def from_environment(cls, api, head):
        if (enabled("OKTIN_Q4_SCREENED_HEAD") and api.thor and head.is_cuda and head.dtype == torch.bfloat16
                and head.is_contiguous() and head.data_ptr() % 32 == 0 and head.shape[1:] == (2048,)
                and len(head) >= 65536 and len(head) % 16 == 0
                and hasattr(api, "oktin_q4_draft_scores") and hasattr(api, "oktin_q4_screened")):
            return cls(api, head)
        return None

    def __init__(self, api, head):
        self.api, self.head = api, head
        self.bounds = head.new_empty((2, len(head) // 16), dtype=torch.float32)
        self.table = pack_head(head, self.bounds)

    def masked_logits(self, x, *, fp32):
        """Only for argmax. Excluded vocabulary rows have score -inf."""
        if (x.shape[1:] != (2048,) or not 1 <= len(x) <= 8 or x.device != self.head.device
                or x.dtype != self.head.dtype or not x.is_contiguous() or x.data_ptr() % 32):
            return project(self.api, x, self.head, fp32=fp32)
        q, sx = quantize_rows(x)
        scores = int8_scores(self.api, q, sx, self.table)
        mask = _tile_mask(scores, x, self.head, _norms(x, q, sx), self.bounds)
        out = x.new_empty(scores.shape, dtype=torch.float32 if fp32 else x.dtype)
        ptrs = x.data_ptr(), self.head.data_ptr(), mask.data_ptr(), out.data_ptr()
        rc = self.api.oktin_q4_screened(*ptrs, len(x), len(self.head), int(fp32),
                                         torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"CUDA screened target projection failed ({rc})")
        return out
