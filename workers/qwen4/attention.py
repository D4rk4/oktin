"""Batch-one Qwen4 attention with persistent GDN and compressed-key caches."""
import torch
import torch.nn.functional as F

from numerics import enabled
from projections import BlockFP8, CheckedFP8, output_projection, prompt_linear
from weights import attention_tiles, project


def norm(x, gain, eps):
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * gain).to(x.dtype)


def stream_norm(api, x, gain, eps):
    """Normalize BF16 streams using a fixed reduction tree for each row."""
    tokens, count, hidden = x.shape
    if (x.dtype != torch.bfloat16 or gain.dtype != torch.float32 or
            gain.shape != (count, hidden) or not gain.is_contiguous()):
        raise ValueError("invalid stream normalization tensors")
    x = x.contiguous()
    out = torch.empty_like(x)
    rc = api.oktin_q4_hc_norm(x.data_ptr(), gain.data_ptr(), out.data_ptr(), tokens, count, hidden,
                              eps, torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"CUDA stream normalization failed ({rc})")
    return out


def append_history(history, rows, rewind):
    padded = torch.cat((history, rows))
    if hasattr(rewind, "defer_history"):
        rewind.defer_history(history, padded)
        return padded
    history.copy_(padded[len(rows):])
    if rewind is not None:
        # Keep the pre-update history and all rows in the existing cat buffer.
        rewind.append(lambda n: history.copy_(padded[n:n + len(history)]))
    return padded


class Conv:
    def __init__(self, tensor, dilation=1, api=None, *, bf16_product=False):
        self.bf16_product = bf16_product
        self.verify_io = (getattr(api, "verify_io", False) and dilation == 1
                          and tensor.shape == (8192, 1, 4) and tensor.dtype == torch.bfloat16)
        self.conv4 = (getattr(api, "oktin_q4_conv4", None) if getattr(api, "thor", False)
                      and dilation == 1 and tensor.dtype == torch.bfloat16
                      and tensor.shape == (8192, 1, 4) else None)
        self.conv_silu = (getattr(api, "oktin_q4_conv_silu", None)
                          if self.conv4 and getattr(api, "bulk", False) else None)
        self.w = tensor.squeeze(1).T.contiguous()
        self.step = dilation
        self.round_ple_sum = False
        self.history = tensor.new_zeros(((len(self.w) - 1) * dilation, len(tensor)))

    def _bf16_conv(self, x, rewind):
        if (x.is_cuda and self.step == 1 and len(self.w) == 4 and x.stride(1) == 1
                and x.size(1) == self.w.size(1) and x.size(1) % 256 == 0):
            from gdn_conv import conv4
            out = conv4(x, self.history, self.w)
            if rewind is None and len(x) >= 3:
                self.history.copy_(x[-3:])
            else:
                append_history(self.history, x, rewind)
            return out
        padded = append_history(self.history, x, rewind)
        acc = torch.zeros_like(x, dtype=torch.float32)
        for i, weight in enumerate(self.w):
            start = i * self.step
            acc.add_((padded[start:start + len(x)] * weight).float())
        return (acc / (1 + torch.exp(-acc))).to(x.dtype)

    def __call__(self, x, rewind=None):
        if self.bf16_product and x.dtype == self.w.dtype == torch.bfloat16:
            return self._bf16_conv(x, rewind)
        if (self.conv_silu and rewind is None and 512 <= len(x) <= 4096
                and x.dtype == self.w.dtype and x.shape == (len(x), 8192)
                and x.stride(1) == 1 and 8192 <= x.stride(0) <= 32768):
            result = x.new_empty(x.shape)
            rc = self.conv_silu(x.data_ptr(), self.history.data_ptr(), self.w.data_ptr(),
                                result.data_ptr(), len(x), x.stride(0), torch.cuda.current_stream().cuda_stream)
            if rc:
                raise RuntimeError(f"CUDA GDN convolution and SiLU failed ({rc})")
            # This copy follows the kernel on its stream. Keep raw QKV for the next chunk.
            self.history.copy_(x[-len(self.history):])
            return result
        padded = append_history(self.history, x, rewind)
        if self.verify_io and 1 <= len(x) <= 8 and x.is_cuda and x.dtype == self.w.dtype:
            from verify_io import conv
            return conv(padded, self.w)
        if self.conv4 is not None and 32 <= len(x) <= 4096 and x.dtype == self.w.dtype:
            result = x.new_empty(x.shape, dtype=torch.float32)
            rc = self.conv4(padded.data_ptr(), self.w.data_ptr(), result.data_ptr(), len(x),
                            torch.cuda.current_stream().cuda_stream)
            if rc:
                raise RuntimeError(f"CUDA GDN convolution failed ({rc})")
        else:
            windows = padded.unfold(0, len(self.history) + 1, 1)
            result = (windows[..., ::self.step].float() * self.w.T).sum(-1)
        if self.round_ple_sum and x.dtype == self.w.dtype == torch.bfloat16:
            # vLLM PLE keeps FP32 taps and rounds the sum before SiLU.
            result = result.bfloat16().float()
        return F.silu(result).to(x.dtype)


class Delta:
    def __init__(self, weights, prefix, c, api):
        self.api = api
        self.hk, self.hv = c.linear_num_key_heads, c.linear_num_value_heads
        self.dk, self.dv = c.linear_key_head_dim, c.linear_value_head_dim
        self.chunk_gdn = None
        if (enabled("OKTIN_Q4_CHUNK_GDN") and api.bulk
                and (self.hk, self.hv, self.dk, self.dv) == (16, 32, 128, 128)):
            from chunk_delta import chunk_gdn
            self.chunk_gdn = chunk_gdn
        self.eps = c.rms_norm_eps
        self.state = torch.zeros(self.hv, self.dv, self.dk, device="cuda", dtype=torch.float32)
        v = self.dv * self.hv
        self.parts = (2 * self.dk * self.hk + v, v, self.hv, self.hv)
        side = getattr(c, "side_fp8", False)
        block = side or getattr(api, "block_qkvz", False)
        self.split_gdn = block or getattr(api, "split_gdn", False)
        self.fp32_gates = getattr(api, "fp32_gates", False)
        self.fp8_in = None
        self.block_qkvz = None
        if block:
            qkvz = weights.linear(prefix, "in_proj_qkv", "in_proj_z")
            if qkvz.shape != (sum(self.parts[:2]), c.hidden_size):
                raise ValueError(f"GDN QKVZ projection shape mismatch in {prefix}")
            self.block_qkvz = BlockFP8(qkvz)
            self.inp = weights.linear(prefix, "in_proj_a", "in_proj_b")
            self.tiles = None
        else:
            self.inp = weights.linear(prefix, "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b")
            self.tiles = attention_tiles(api, self.inp[:-2 * self.hv] if self.split_gdn else self.inp)
        if not block and enabled("OKTIN_Q4_FP8_QKVZ") and api.bulk:
            if not self.split_gdn or self.inp.shape != (12352, 2048):
                raise ValueError("FP8 QKVZ requires split GDN for Qwen4 35B")
            from gate_math import RowFP8
            self.fp8_in = RowFP8(self.inp[:-2 * self.hv])
        self.proj = weights.linear(prefix, "out_proj")
        if side or getattr(api, "fp8_gdn_out", False):
            self.fp8_out = BlockFP8(self.proj)
            self.proj = None
        else:
            self.fp8_out = CheckedFP8.prepare(api, self.proj)
        self.conv = Conv(weights.cuda(prefix + "conv1d.weight"), api=api,
                         bf16_product=enabled("OKTIN_Q4_GDN_BF16_PRODUCT"))
        self.rate = -weights.cuda(prefix + "A_log").float().exp()
        self.bias = weights.cuda(prefix + "dt_bias").float()
        self.fla = None
        cute = enabled("OKTIN_Q4_CUTE_GDN")
        if (enabled("OKTIN_Q4_FLA_GDN") or cute) and api.bulk and self.dk == self.dv == 128:
            if self.chunk_gdn is not None or not self.fp32_gates:
                raise ValueError("FLA requires FP32 gates and replaces CHUNK_GDN")
            if cute:
                from gate_math import cute_chunk as chunk_gated_delta_rule
            else:
                from vllm.third_party.flash_linear_attention.ops.chunk import chunk_gated_delta_rule
            from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import fused_post_conv_prep
            self.fla = fused_post_conv_prep, chunk_gated_delta_rule
            self.a_log = weights.cuda(prefix + "A_log")
            self.dt_bias = weights.cuda(prefix + "dt_bias")
        self.gain = weights.cuda(prefix + "norm.weight")
        self.gate = {"sigmoid": torch.sigmoid, "silu": F.silu}[c.output_gate_type]
        self.norm_gate = (getattr(api, "oktin_q4_norm_gate", None)
                          if api.bulk and c.output_gate_type == "sigmoid" and (self.hv, self.dv) == (32, 128)
                          and self.gain.shape == (128,) and self.gain.dtype == torch.bfloat16
                          and self.gain.is_contiguous() else None)
        rows = 2 * self.hv if block else sum(self.parts)
        if self.inp.shape != (rows, c.hidden_size) or self.conv.w.size(1) != self.parts[0]:
            raise ValueError(f"GDN projection shape mismatch in {prefix}")

    def reset(self):
        self.state.zero_()
        self.conv.history.zero_()

    def _inputs(self, x, *, prompt_lengths=None):
        if not self.split_gdn:
            return project(self.api, x, self.inp, self.tiles).split(self.parts, -1)
        # Checkpoint order in this buffer is A,B. Preserve it when separating
        # the narrow projection. Use the same GEMM at every verification width.
        width = sum(self.parts[:2])
        if getattr(self, "block_qkvz", None) is not None:
            qkvz = self.block_qkvz(x)
            width = 0  # Only A and B remain in the BF16 matrix.
        elif (getattr(self, "fp8_in", None) is not None and 128 <= len(x) <= 4096
              and len(x) % 16 == 0 and x.is_contiguous()):
            qkvz = self.fp8_in(x)
        else:
            qkvz = project(self.api, x, self.inp[:width], self.tiles)
        if prompt_lengths is not None:
            # At 384 rows Thor selects another reduction for the 64 A/B gates.
            ab = prompt_linear(x, self.inp[width:], prompt_lengths, 8)
        else:
            rows = F.pad(x, (0, 0, 0, 8 - len(x))) if len(x) < 8 else x
            ab = F.linear(rows, self.inp[width:])[:len(x)]
        return qkvz.split(self.parts[:2], -1) + ab.split(self.parts[2:], -1)

    def _beta(self, b):
        return (b.float().sigmoid() if self.fp32_gates else b.sigmoid().float()).contiguous()

    def _prefill(self, qkv, a, b):
        prepare, chunk = self.fla
        q, k, v, log_decay, beta = prepare(qkv, a.contiguous(), b.contiguous(), self.a_log,
                                            self.dt_bias, self.hk, self.dk, self.dv)
        # FLA expects log decay and a batch axis. The persistent worker state
        # stays in [value head, value dim, key dim] across the decode boundary.
        out, end = chunk(q[None], k[None], v[None], log_decay[None], beta[None],
                         initial_state=self.state[None], output_final_state=True)
        self.state.copy_(end[0])
        return out[0]

    def __call__(self, x, *_, rewind=None):
        n = len(x)
        raw, z, a, b = self._inputs(x)
        qkv = self.conv(raw, rewind).contiguous()
        # A 3968 + 128 split must use the same chunk recurrence throughout.
        # Swapping to the recurrent decode kernel changes the saved prefix.
        if self.fla is not None and rewind is None and 128 <= n <= 4096:
            out = self._prefill(qkv, a, b)
            return self._output(out, z)
        if (getattr(self.api, "verify_io", False) and self.fp32_gates and self.split_gdn
                and a.is_cuda and self.hv == 32 and 1 <= n <= 8
                and a.stride() == b.stride() == (64, 1)
                and self.rate.is_contiguous() and self.bias.is_contiguous()):
            from verify_io import gates
            decay, beta = gates(a, b, self.bias, self.rate)
        else:
            decay = (self.rate * F.softplus(a.float() + self.bias)).exp().contiguous()
            beta = self._beta(b)
        out = x.new_empty((n, self.hv, self.dv))

        def advance(count):
            rc = self.api.oktin_q4_gdn(qkv.data_ptr(), decay.data_ptr(), beta.data_ptr(),
                                      self.state.data_ptr(), out.data_ptr(), count, self.hk, self.hv,
                                      self.dk, self.dv, torch.cuda.current_stream().cuda_stream)
            if rc:
                raise RuntimeError(f"CUDA GDN launch failed ({rc})")

        replay = getattr(rewind, "replay", None)
        if self.chunk_gdn is not None and rewind is None and 512 <= n <= 4096:
            self.chunk_gdn(qkv, decay, beta, self.state, out)
        elif replay is not None:
            records = replay.records[self.state.data_ptr()]
            rc = self.api.oktin_q4_gdn_replay(
                qkv.data_ptr(), decay.data_ptr(), beta.data_ptr(), self.state.data_ptr(),
                out.data_ptr(), n, self.hk, self.hv, self.dk, self.dv, records.data_ptr(),
                replay.control.data_ptr(), torch.cuda.current_stream().cuda_stream)
            if rc:
                raise RuntimeError(f"CUDA GDN replay failed ({rc})")
        else:
            advance(n)
            if rewind is not None:
                rewind.append(advance)
        return self._output(out, z)

    def _output(self, out, z):
        n = len(out)
        if (isinstance(self.fp8_out, BlockFP8) and getattr(self.api, "prefill_io", False)
                and out.is_cuda and out.size(2) == 128 and out.size(1) % 8 == 0
                and ((512 <= n <= 4096 and n % 16 == 0) or (1 <= n <= 8 and getattr(self.api, "verify_io", False)))
                and out.is_contiguous() and z.stride(1) == 1 and self.gain.is_contiguous()):
            from prefill_io import gated_fp8
            return self.fp8_out.from_packed(*gated_fp8(out, z, self.gain, self.eps, self.gate is F.silu))
        return output_projection(self.api, self._gated(out, z), self.proj, self.fp8_out)

    def _gated(self, out, z):
        if getattr(self, "fp32_gates", False):
            if (out.is_cuda and out.size(2) == 128 and out.size(1) % 8 == 0 and out.is_contiguous()
                    and z.stride(1) == 1 and self.gain.is_contiguous()):
                from gate_math import norm_gate
                return norm_gate(out, z, self.gain, self.eps, self.gate is F.silu)
            y = F.rms_norm(out.float(), (out.size(-1),), self.gain.float(), self.eps)
            return (y.flatten(1) * self.gate(z.float())).to(out.dtype)
        if (self.norm_gate and 512 <= len(out) <= 4096 and out.dtype == z.dtype == torch.bfloat16
                and out.is_contiguous() and z.stride(1) == 1 and 4096 <= z.stride(0) <= 32768):
            result = z.new_empty(z.shape)
            rc = self.norm_gate(out.data_ptr(), z.data_ptr(), self.gain.data_ptr(), result.data_ptr(),
                                len(out), z.stride(0), self.eps, torch.cuda.current_stream().cuda_stream)
            if rc:
                raise RuntimeError(f"CUDA GDN normalization and gate failed ({rc})")
            return result
        y = norm(out, 1.0, self.eps) * self.gain
        return (y.flatten(1) * self.gate(z.float())).to(out.dtype)


def rotary(x, angles):
    cos, sin = angles
    a, b, tail = x.split([cos.size(-1), cos.size(-1), x.size(-1) - 2 * cos.size(-1)], -1)
    return torch.cat(((a * cos - b * sin).to(x.dtype), (b * cos + a * sin).to(x.dtype), tail), -1)


def index_rotary(x, angles, *, key):
    """Reproduce the observed BF16 product boundaries of QSA prepare on Thor."""
    cos, sin = angles
    if cos.dtype == x.dtype:
        return rotary(x, angles)
    d = cos.size(-1)
    a, b, tail = x.split([d, d, x.size(-1) - 2 * d], -1)
    # One product is materialized before the multiply-add. The compressed
    # key kernel rounds the cosine product for the imaginary component.
    real = a * cos - (b * sin).to(x.dtype)
    imag = (b * cos).to(x.dtype) + a * sin if key else b * cos + (a * sin).to(x.dtype)
    return torch.cat((real.to(x.dtype), imag.to(x.dtype), tail), -1)


class Positions:
    def __init__(self, c):
        p = c.rope_parameters
        width = int(c.head_dim * p.get("partial_rotary_factor", 1.0))
        if width % 2 or width > min(c.head_dim, c.indexer_head_dim):
            raise ValueError("invalid rotary width")
        steps = torch.arange(0, width, 2, device="cuda", dtype=torch.float32) / width
        self.thor_rope = enabled("OKTIN_Q4_THOR_ROPE")
        self.inv_freq = 1.0 / (p["rope_theta"] ** steps) if self.thor_rope else p["rope_theta"] ** -steps
        self.ids = torch.arange(c.context + c.indexer_compress_ratio, device="cuda")

    def angles(self, positions):
        phase = positions.float()[:, None, None] * self.inv_freq
        cos, sin = phase.cos().bfloat16(), phase.sin().bfloat16()
        # Share the rounded table across layers. Widen it once so the
        # main Q/K rotation can accumulate before converting back to BF16.
        return (cos.float(), sin.float()) if self.thor_rope else (cos, sin)


class Attention:
    def __init__(self, weights, prefix, c, positions, api):
        self.api = api
        self.c, self.positions = c, positions
        self.h, self.k, self.d = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.r, self.budget = c.indexer_compress_ratio, c.indexer_budget
        self.i, self.j = c.indexer_n_heads, c.indexer_head_dim
        self.inp = weights.linear(prefix, "q_proj", "k_proj", "v_proj", "indexer.index_qk_proj")
        side = getattr(c, "side_fp8", False)
        self.tiles = None if side else attention_tiles(api, self.inp)
        self.proj = weights.linear(prefix, "o_proj")
        self.fp8_in = None
        self.parts = (2 * self.h * self.d, self.k * self.d, self.k * self.d, self.i * self.j, self.j)
        self.gains = [1 + weights.cuda(prefix + key + ".weight").float()
                      for key in ("q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm")]
        blocks = (c.context + self.r - 1) // self.r
        use_fp8_kv = getattr(c, "fp8_kv", False)
        kv_dtype = torch.float8_e4m3fn if use_fp8_kv else self.inp.dtype
        self.keys = self.inp.new_zeros((c.context, self.k, self.d), dtype=kv_dtype)
        if use_fp8_kv and not self._can_compact(1):
            raise ValueError("OKTIN_Q4_FP8_KV requires compact QSA for all widths including SHORT_QSA")
        self.values = torch.zeros_like(self.keys)
        # A spare block absorbs a partial write in a fixed-size CUDA graph.
        self.raw = self.inp.new_zeros(((blocks + 1) * self.r, self.j))
        # Prefill gathers contiguous rows. Verification streams contiguous
        # columns. The two BF16 layouts together replace the FP32 pool.
        self.columns = None
        if (getattr(api, "verify_io", False) and api.thor and blocks >= 8192
                and (self.i, self.j, self.r) == (4, 128, 4)
                and self.inp.dtype == torch.bfloat16 and self.inp.is_cuda):
            self.columns = self.inp.new_zeros(128, ((blocks + 128) // 128) * 128)
        dtype = torch.float32 if api.thor and self.columns is None else self.inp.dtype
        self.pool = self.inp.new_zeros((blocks + 1, self.j), dtype=dtype)
        if side:
            self.fp8_in = BlockFP8(self.inp)
            self.fp8_out = BlockFP8(self.proj)
            self.inp = self.proj = None
        else:
            self.fp8_out = CheckedFP8.prepare(api, self.proj)

    def _inputs(self, x, indexed=True):
        parts = self.parts if indexed else self.parts[:3]
        if getattr(self, "fp8_in", None) is not None:
            return self.fp8_in(x).split(self.parts, -1)[:len(parts)]
        weight = self.inp if indexed else self.inp[:sum(parts)]
        return project(self.api, x, weight, self.tiles).split(parts, -1)

    def reset(self):
        # All accessible slots are overwritten before reading, even after cancellation.
        pass

    def _append_groups(self, ik, pos):
        r = self.r
        self.raw.index_copy_(0, pos, ik)
        offsets = self.positions.ids[:r]
        # Consecutive rows close at most ceil(n/r) blocks, starting at
        # floor(pos[0]/r). The last candidate may be incomplete. Never read
        # rejected keys from its suffix or touch a block before the prefix.
        if (pos.is_cuda and getattr(self.api, "verify_io", False) and 1 <= len(pos) <= 8
                and (r, self.j) == (4, 128) and self.positions.thor_rope
                and self.positions.inv_freq.shape == (32,) and pos.is_contiguous()):
            from verify_io import close_groups
            complete, blocks, means, angles = close_groups(self.raw, pos, self.positions.inv_freq)
        else:
            complete = (pos + 1) // r
            blocks = pos[::r] // r
            blocks.masked_fill_(blocks >= complete[-1:], len(self.pool) - 1)
            starts = blocks * r
            rows = (starts[:, None] + offsets).flatten()
            means = self.raw.index_select(0, rows).view(-1, r, self.j).float().mean(1).to(ik.dtype)
            angles = self.positions.angles(starts)
        keys = self._rotate(means[:, None], self.gains[3], angles, index=True, key=True)[:, 0]
        self.pool.index_copy_(0, blocks, keys.to(self.pool.dtype))
        if getattr(self, "columns", None) is not None:
            self.columns.index_copy_(1, blocks, keys.T)
        return offsets, complete

    def _index(self, iq, ik, pos, angles, limit, compact=False):
        offsets, complete = self._append_groups(ik, pos)
        r = self.r
        if limit <= self.budget:
            return None
        q = self._rotate(iq.view(-1, self.i, self.j), self.gains[2], angles, index=True)
        chosen = self._select(q, complete, limit // r)
        if compact:
            return chosen
        if (chosen.is_cuda and getattr(self.api, "verify_io", False) and 1 <= len(q) <= 8 and r == 4
                and chosen.shape[1:] == (512,) and chosen.is_contiguous() and pos.is_contiguous()):
            from verify_io import expand
            return expand(chosen, pos)
        rows = (chosen[..., None] * r + offsets).flatten(1)
        # Unfilled top-k slots and the trailing partial block are disjoint.
        tail = complete[:, None] * r + offsets[:-1]
        valid = torch.cat((rows < complete[:, None] * r, tail <= pos[:, None]), 1)
        rows = torch.cat((rows, tail), 1).masked_fill_(~valid, 0)
        return rows, valid

    def _select(self, q, complete, count):
        n = len(q)
        fn = getattr(self.api, "fused_topk", None)
        paired = getattr(self.api, "paired_index", False)
        fast = getattr(self.api, "fast_index", False) and (paired or count > 4096 or fn is None or n < 2048)
        if ((fast or (fn is not None and n >= 2048)) and 512 <= n <= 4096 and 512 <= count <= 65536
                and (self.r, self.budget, self.i, self.j) == (4, 2048, 4, 128)
                and q.dtype == torch.bfloat16 and q.is_contiguous()
                and complete.dtype == torch.long and complete.is_contiguous()):
            if fast:
                from fast_qsa import select
                return select(q, self.pool[:count], complete, paired=paired)
            keys = self.pool[:count].bfloat16()
            chosen = complete.new_empty((n, 512))
            parts = (count + 4095) // 4096
            scratch = complete.new_empty((n, parts, 512)) if parts > 1 else None
            rc = fn(q.data_ptr(), keys.data_ptr(), complete.data_ptr(),
                    scratch.data_ptr() if scratch is not None else None, chosen.data_ptr(),
                    n, count, torch.cuda.current_stream().cuda_stream)
            if rc == 0:
                return chosen
            if rc != 801:
                raise RuntimeError(f"CUDA fused QSA index failed ({rc})")
        scores = self._scores(q, count)
        scores.masked_fill_(self.positions.ids[:count] >= complete[:, None], -torch.inf)
        return scores.topk(self.budget // self.r, sorted=False).indices

    def _scores(self, q, count):
        pool = self.pool[:count]
        # Below 8192 groups the reference GEMM can split the reduction
        # differently by verification width. Preserve those exact scores.
        if (getattr(self, "columns", None) is not None and 1 <= len(q) <= 8
                and 8192 <= count <= len(pool) and count % 128 == 0
                and q.dtype == torch.bfloat16 and q.is_contiguous()):
            from verify_io import column_scores
            return column_scores(q, self.columns, count)
        if (self.api.bulk and 32 <= len(q) <= 4096 and 1 <= count <= 262144
                and (self.i, self.j) == (4, 128) and hasattr(self.api, "oktin_q4_index")
                and q.dtype == torch.bfloat16 and q.is_contiguous()):
            # These keys were widened from BF16 for decode. Narrow once per
            # chunk and write only the head-reduced score matrix to memory.
            keys = pool.bfloat16()
            scores = q.new_empty((len(q), count), dtype=torch.float32)
            rc = self.api.oktin_q4_index(q.data_ptr(), keys.data_ptr(), scores.data_ptr(),
                                         len(q), count, torch.cuda.current_stream().cuda_stream)
            if rc == 0:
                return scores
            if rc != 801:
                raise RuntimeError(f"CUDA QSA index failed ({rc})")
        return (q.float() @ pool.float().T).relu_().sum(1)

    def _head_norm(self, x, gain):
        # The two KV heads of the 35B checkpoint make a very short reduction.
        # A shape-dependent RMS rounding error here persists in the key cache.
        n = len(x)
        if self.api.thor and self.d == 256 and n < 8:
            x = F.pad(x, (0, 0, 0, 0, 0, 8 - n))
        return norm(x, gain, self.c.rms_norm_eps)[:n]

    def _rotate(self, x, gain, angles, *, index=False, key=False, bulk=True):
        if (x.is_cuda and getattr(self.api, "verify_io", False) and self.d == 256 and 1 <= len(x) <= 8
                and x.size(2) == (128 if index else 256) and x.stride(-1) == 1
                and x.dtype == torch.bfloat16 and gain.dtype == torch.float32
                and gain.numel() == x.size(2) and gain.is_contiguous()
                and all(angle.shape == (len(x), 1, 32) and angle.is_contiguous()
                        and angle.dtype == torch.float32 for angle in angles)):
            from verify_io import rotate
            return rotate(x, gain, angles, self.c.rms_norm_eps, key=key)
        if index:
            return index_rotary(self._head_norm(x, gain), angles, key=key)
        if (bulk and getattr(self.api, "qk_prep", False) and 512 <= len(x) <= 4096
                and x.size(2) == 256 and x.stride(-1) == 1 and x.dtype == torch.bfloat16
                and gain.numel() == 256 and gain.is_contiguous()
                and all(angle.shape == (len(x), 1, 32) and angle.is_contiguous()
                        and angle.dtype == torch.float32 for angle in angles)):
            from fast_qsa import prepare
            return prepare(x, gain, angles, self.c.rms_norm_eps)
        return rotary(self._head_norm(x, gain), angles)

    def _can_pack_qsa(self, q, rows):
        n, width = rows.shape
        # Per-token verification must retain its original matmul strides.
        return (getattr(self.api, "pack_qsa", False) and q.is_cuda
                and n > (8 if self.api.thor else 1) and self.k > 1 and n * self.k <= 65535
                and self.d == 256 and 0 < width <= 65536
                and rows.dtype == torch.long and rows.is_contiguous()
                and self.keys.is_contiguous() and self.values.is_contiguous()
                and q.dtype == self.keys.dtype == self.values.dtype == torch.bfloat16)

    def _sparse(self, q, rows, valid):
        if self.keys.dtype == torch.float8_e4m3fn:
            raise ValueError("E4M3 KV cannot use the BF16 sparse fallback")
        n, width = rows.shape
        # Gather into the batch layout used by both matrix products. Folding
        # the two KV heads after a transpose otherwise copies the whole cache
        # selection a second time. Small batches can change the BF16 QK
        # reduction when the strides change, so keep their original layout.
        thor = self.api.thor and (self.h, self.k, self.d, width) == (16, 2, 256, 2051)
        direct = thor and n >= 32
        verify = getattr(self.api, "verify_qsa", None) if 1 <= n <= 8 else None
        short = verify is not None and (self.h, self.k, self.d, width) == (16, 2, 256, 2051)
        if ((short or direct) and self.api.bulk and n <= 4096 and len(self.keys) <= 1048576
                and hasattr(self.api, "oktin_q4_qsa")
                and q.dtype == torch.bfloat16 and rows.dtype == torch.long and valid.dtype == torch.bool
                and q.is_contiguous() and rows.is_contiguous() and valid.is_contiguous()):
            out = torch.empty_like(q)
            inputs = (q.data_ptr(), self.keys.data_ptr(), self.values.data_ptr(),
                      rows.data_ptr(), valid.data_ptr())
            outputs = (out.data_ptr(), n, len(self.keys), torch.cuda.current_stream().cuda_stream)
            fused = verify if short else getattr(self.api, "fused_qsa", None)
            if fused is not None:
                rc = fused(*inputs, *outputs)
                if rc == 0:
                    return out.view(n, -1)
                if rc != 801:
                    raise RuntimeError(f"CUDA fused QSA failed ({rc})")
            if direct:
                scores = q.new_empty((n, self.h, width), dtype=torch.float32)
                prob = q.new_empty(scores.shape)
                rc = self.api.oktin_q4_qsa(*inputs, scores.data_ptr(), prob.data_ptr(), *outputs)
                if rc == 0:
                    return out.view(n, -1)
                if rc != 801:  # cudaErrorNotSupported on older PTX.
                    raise RuntimeError(f"CUDA QSA prefill failed ({rc})")
        batched_pv = thor and 2 <= n <= 8 and getattr(self.api, "batched_pv", False)
        if direct or batched_pv:
            heads = self.positions.ids[:self.k, None]
            indices = (rows[:, None] * self.k + heads).flatten()

        # With multiple rows and KV heads, matmul folds the first two axes
        # by copying the transposed views. Materialize those exact layouts
        # directly. Making K contiguous *before* its transpose changes QK.
        pack = not direct and self._can_pack_qsa(q, rows)

        def gather(cache, packed, *, key=False):
            if pack:
                from fast_qsa import pack_cache
                return pack_cache(cache, rows, key=key)
            if packed:
                data = cache.view(-1, self.d).index_select(0, indices)
                data = data.view(n, self.k, width, self.d)
            else:
                data = cache.index_select(0, rows.flatten()).view(n, width, self.k, self.d).transpose(1, 2)
            return data.transpose(-1, -2) if key else data

        def product(a, b):
            # Keep QK per token during verification. Batching it can change
            # BF16 accumulation even when the value product matches.
            if self.api.thor and 1 < n <= 8:
                return torch.cat([x @ y for x, y in zip(a.split(1), b.split(1))])
            return a @ b

        q = q.view(n, self.k, self.h // self.k, self.d)
        scores = product(q, gather(self.keys, direct, key=True))
        scores = scores.float().mul_(self.d ** -0.5).masked_fill_(~valid[:, None, None], -torch.inf)
        prob = scores.softmax(-1).to(q.dtype)
        values = gather(self.values, direct or batched_pv)
        return (prob @ values if batched_pv else product(prob, values)).reshape(n, -1)

    def _store_kv(self, k, v, pos, angles):
        k = self._rotate(k.view(len(pos), self.k, self.d), self.gains[1], angles)
        if self.keys.dtype == torch.float8_e4m3fn:
            from fast_qsa import store_fp8
            store_fp8(k, v.view(len(pos), self.k, self.d), self.keys, self.values, pos)
            return
        self.keys.index_copy_(0, pos, k)
        self.values.index_copy_(0, pos, v.view(len(pos), self.k, self.d))

    def append_only(self, x, pos, angles):
        # Same projection geometry, RoPE and pooling as a full call. Only
        # the last layer is eligible. No later layer needs its attention output.
        _, k, v, _, ik = self._inputs(x)
        self._append_groups(ik, pos)
        self._store_kv(k, v, pos, angles)

    def _can_compact(self, n):
        minimum = 1 if getattr(self.api, "short_qsa", False) else 512
        return (getattr(self.api, "fast_qsa", False) and minimum <= n <= 4096
                and (self.d, self.r, self.budget, self.i, self.j) == (256, 4, 2048, 4, 128)
                and 0 < self.k <= self.h and self.h % self.k == 0
                and len(self.keys) <= 1048576)

    def __call__(self, x, pos, angles, limit, indexed=True, rewind=None):
        n = len(x)
        if indexed:
            qg, k, v, iq, ik = self._inputs(x)
            compact = (self._can_compact(n) and qg.is_cuda and qg.dtype == torch.bfloat16
                       and qg.stride(-1) == 1 and pos.is_contiguous())
            selection = self._index(iq, ik, pos, angles, limit, compact)
        else:
            if limit > self.budget:
                raise ValueError("dense request exceeds index budget")
            compact = False
            qg, k, v = self._inputs(x, indexed=False)
            selection = None
        q, gate = qg.view(n, self.h, 2 * self.d).chunk(2, -1)
        q = self._rotate(q, self.gains[0], angles)
        self._store_kv(k, v, pos, angles)
        if selection is None:
            mask = self.positions.ids[:limit] <= pos[:, None]
            y = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None], self.keys[:limit].to(q.dtype).transpose(0, 1)[None],
                self.values[:limit].to(q.dtype).transpose(0, 1)[None], attn_mask=mask, enable_gqa=True)
            y = y[0].transpose(0, 1).reshape(n, -1)
        elif compact:
            from fast_qsa import prefill
            y = prefill(q, gate, self.keys, self.values, selection, pos,
                        match_tiles=getattr(self.api, "short_qsa", False),
                        grouped=getattr(self.api, "grouped_qsa", False))
            return output_projection(self.api, y, self.proj, self.fp8_out)
        else:
            y = self._sparse(q, *selection)
        if getattr(self.api, "short_qsa", False):
            if (self.d == 256 and y.is_cuda and y.is_contiguous() and gate.stride(-1) == 1
                    and y.dtype == gate.dtype == torch.bfloat16):
                from fast_qsa import apply_gate
                y = apply_gate(y, gate)
            else:
                y = (y.float() * gate.float().sigmoid().reshape_as(y)).to(y.dtype)
        else:
            y = y * gate.reshape(n, -1).sigmoid()
        return output_projection(self.api, y, self.proj, self.fp8_out)
