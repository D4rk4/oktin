"""Opt-in ModelOpt NVFP4 experts for FlashInfer CuTe-DSL and CUTLASS.

The up/gate groups and scale coordinates follow FlashInfer's public
interleave_cute_dsl_moe_weights and convert_sf_to_mma_layout contracts.
Pack checkpoint bytes directly, without a second copy of the expert weights.
https://github.com/flashinfer-ai/flashinfer/tree/main/flashinfer/fused_moe/cute_dsl
"""
import torch

from numerics import enabled


def supports_layout(h, m):
    """GEMM1 packs [2*m, h] and GEMM2 [h, m] in 128-row, 4x16-column tiles."""
    return h > 0 and h % 128 == 0 and m > 0 and m % 64 == 0


def _swizzle(scales):
    """E4M3 blocks of 16, swizzled as 128 rows by 4 scale columns."""
    n, rows, blocks = scales.shape
    tiles = scales.view(n, rows // 128, 4, 32, blocks // 4, 4)
    return tiles.permute(0, 1, 4, 3, 2, 5).contiguous()


def _mma(scales):
    storage = _swizzle(scales.cuda())
    return storage.view(torch.float8_e4m3fn).permute(3, 4, 1, 5, 2, 0)


def cutlass_route(logits, k, renorm):
    """Use the same softmax reduction and tie order as the CUDA vLLM router."""
    from vllm import _custom_ops as ops
    weights = logits.new_empty((len(logits), k), dtype=torch.float32)
    ids = torch.empty_like(weights, dtype=torch.int32)
    ops.topk_softmax(weights, ids, torch.empty_like(ids), logits, renorm)
    return weights, ids


def cutlass_shared(x, up, down):
    # The Qwen4Exp shared expert kernels use a BF16 SiLU boundary before multiplying.
    from vllm.models.qwen4_exp.nvidia import low_latency_gemm  # registers the op
    gemm = torch.ops.vllm.qwen4_exp_low_latency_gemm
    both = gemm(x, up)
    hidden = both.new_empty((len(x), both.size(1) // 2))
    torch.ops._C.silu_and_mul(hidden, both)
    return gemm(hidden, down)


class W4A4:
    def __init__(self, n, h, m, k, *, cutlass=False):
        if not supports_layout(h, m):
            raise ValueError("W4A4 requires hidden divisible by 128 and intermediate divisible by 64")
        self.cutlass = cutlass
        self.n, self.h, self.m, self.k = n, h, m, k
        self.w1 = torch.empty((n, 2 * m, h // 2), dtype=torch.uint8)
        self.w2 = torch.empty((n, h, m // 2), dtype=torch.uint8)
        self.sf1 = torch.empty((n, 2 * m, h // 16), dtype=torch.uint8)
        self.sf2 = torch.empty((n, h, m // 16), dtype=torch.uint8)
        self.gains = torch.empty((n, 3), dtype=torch.float32)
        self.inputs = torch.empty_like(self.gains)

    def load(self, i, j, w, s, gain, activation):
        if any(t.dtype != torch.float32 or t.numel() != 1 for t in (gain, activation)):
            raise ValueError(f"W4A4 requires scalar FP32 scales for expert {i}, projection {j}")
        self.gains[i, j] = gain.reshape(())
        self.inputs[i, j] = activation.reshape(())
        if j == 2:
            self.w2[i].copy_(w)
            self.sf2[i].copy_(s)
        elif self.cutlass:
            # CUTLASS consumes whole up and gate matrices in this order.
            self.w1[i].chunk(2)[1 - j].copy_(w)
            self.sf1[i].chunk(2)[1 - j].copy_(s)
        else:
            # CuTe's SwiGLU consumes up[0:64], gate[0:64], up[64:128], ...
            for dest, src in ((self.w1, w), (self.sf1, s)):
                dest[i].view(-1, 2, 64, src.size(1))[:, 1 - j].copy_(src.view(-1, 64, src.size(1)))

    def upload(self, runner=None):
        for scales in (self.gains, self.inputs):
            if not (torch.isfinite(scales) & (scales > 0)).all():
                raise ValueError("W4A4 requires finite positive scales")
        if not torch.equal(self.gains[:, 0], self.gains[:, 1]):
            raise ValueError("W4A4 requires identical gate and up weight scales per expert")
        # One calibrated range covers all tokens and experts per GEMM. Quantize
        # with its inverse and fold dequantization into the per-expert alphas.
        a1, a2 = self.inputs[:, :2].max(), self.inputs[:, 2].max()
        self.x_scale = a1.reciprocal().reshape(1).cuda()
        self.mid_scale = a2.reciprocal().repeat(self.n).cuda()
        self.alpha1 = (self.gains[:, 0] * a1).cuda()
        self.alpha2 = (self.gains[:, 2] * a2).cuda()
        self.w1, self.w2 = self.w1.cuda(), self.w2.cuda()
        if self.cutlass:
            return self._upload_cutlass()
        try:
            from flashinfer import fp4_quantize
            from flashinfer.fused_moe import CuteDslMoEWrapper
        except ImportError as exc:
            raise RuntimeError("W4A4 requires FlashInfer with CuTe-DSL for Thor") from exc
        self.quantize = fp4_quantize
        if runner is None:
            runner = CuteDslMoEWrapper(
                num_experts=self.n, top_k=self.k, hidden_size=self.h, intermediate_size=self.m,
                use_cuda_graph=True, use_fused_finalize=False, quant_mode="w4a4", output_dtype=torch.bfloat16)
        self.runner = runner
        # Thor, FlashInfer 0.7.4. The two-CTA tile is slower for very short
        # blocks. Only use it when the wrapper supports both grouped GEMMs.
        tile = ((256, 128), (2, 1), False)
        verify = (256, tile, tile)
        bulk = (256, tile, ((256, 128), (2, 2), False))
        use_verify = enabled("OKTIN_Q4_VERIFY_MOE")
        use_bulk = enabled("OKTIN_Q4_PREFILL_MOE")
        valid = getattr(runner, "get_valid_tactics", tuple)() if use_verify or use_bulk else ()
        self.verify_tactic = verify if use_verify and verify in valid else None
        self.prefill_tactic = bulk if use_bulk and bulk in valid else None
        self.sf1, self.sf2 = _mma(self.sf1), _mma(self.sf2)

    def _upload_cutlass(self):
        from flashinfer import fp4_quantize
        from flashinfer.fused_moe import cutlass_fused_moe

        self.runner = cutlass_fused_moe
        self.quantize = fp4_quantize
        self.w1 = self.w1.view(torch.int64)
        self.w2 = self.w2.view(torch.int64)
        self.sf1 = _swizzle(self.sf1.cuda()).view_as(self.sf1).view(torch.int32)
        self.sf2 = _swizzle(self.sf2.cuda()).view_as(self.sf2).view(torch.int32)
        self.quant_scales = [self.x_scale.repeat(self.n), self.sf1, self.alpha1,
                             self.mid_scale, self.sf2, self.alpha2]

    def _cutlass(self, x, ids, probs):
        packed, sf = self.quantize(x.contiguous(), self.x_scale, is_sf_swizzled_layout=True,
                                   nvfp4_4over6=None)
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        self.runner(input=packed, input_sf=sf.view(torch.float8_e4m3fn),
                    token_selected_experts=ids.contiguous(), token_final_scales=probs.contiguous(),
                    fc1_expert_weights=self.w1, fc2_expert_weights=self.w2,
                    output=out, output_dtype=out.dtype, quant_scales=self.quant_scales)
        return out

    def warmup(self):
        """Compile once outside the first speculative graph at each short width."""
        device = self.w1.device
        x = torch.zeros(8, self.h, dtype=torch.bfloat16, device=device)
        ids = torch.arange(self.k, dtype=torch.int32, device=device).repeat(8, 1)
        probs = torch.full((8, self.k), 1 / self.k, dtype=torch.float32, device=device)
        for n in range(1, 9):
            self(x[:n], ids[:n], probs[:n])

    def __call__(self, x, ids, probs):
        if (x.ndim != 2 or x.size(1) != self.h or x.dtype != torch.bfloat16
                or ids.shape != (len(x), self.k) or probs.shape != ids.shape
                or ids.dtype != torch.int32 or probs.dtype != torch.float32
                or any(t.device != self.w1.device for t in (x, ids, probs))):
            raise ValueError("invalid W4A4 expert inputs")
        if self.cutlass:
            return self._cutlass(x, ids, probs)
        # Gather GEMM reads the input scales in row-major order. GEMM1
        # requantizes the SwiGLU result for GEMM2. Two-stage finalization
        # avoids atomic addition order affecting greedy verification.
        packed, sf = self.quantize(x.contiguous(), self.x_scale, is_sf_swizzled_layout=False,
                                   nvfp4_4over6=None)
        tactic = self.verify_tactic if 4 <= len(x) <= 8 else None
        if len(x) == 4096:
            tactic = self.prefill_tactic
        return self.runner.run(
            x=packed, x_sf=sf.view(torch.float8_e4m3fn).unsqueeze(-1),
            token_selected_experts=ids.contiguous(), token_final_scales=probs.contiguous(),
            w1_weight=self.w1, w1_weight_sf=self.sf1, w1_alpha=self.alpha1,
            fc2_input_scale=self.mid_scale, w2_weight=self.w2, w2_weight_sf=self.sf2,
            w2_alpha=self.alpha2, nvfp4_4over6=None, tactic=tactic)
