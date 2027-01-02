"""Text-only Qwen4-MoE. PyTorch owns the BF16 graph, Oktin the routed MLP and GDN."""
import math

import torch
import torch.nn.functional as F

from attention import Attention, Conv, Delta, Positions, append_history, stream_norm
from numerics import enabled
from projections import BlockFP8, fixed_panel
from weights import Experts, Weights, project


def select_experts(logits, k, renorm, *, stable=False):
    # Keep checkpoint precision for logits and FP32 for the softmax and expert sum.
    if stable and logits.is_cuda and logits.stride(-1) == 1 and logits.size(1) <= 4096:
        from gate_math import route
        return route(logits, renorm, k)
    probs = logits.float().softmax(-1)
    if stable:
        ids = logits.argsort(dim=-1, descending=True, stable=True)[:, :k]
        values = probs.gather(-1, ids)
    else:
        values, ids = probs.topk(k)
    if renorm:
        values = values / values.sum(-1, keepdim=True)
    return values, ids


class Mixer:
    def __init__(self, weights, prefix, c, api, inject=True):
        self.api = api
        self.h, self.n, self.eps = c.hidden_size, c.hc_count, c.rms_norm_eps
        self.fp32_gates = getattr(api, "fp32_gates", False)
        weight = weights.cuda(prefix + "hc_norm.weight").view(self.n, self.h).contiguous()
        self.gain = weight if self.fp32_gates else 1 + weight.float()
        names = ["input_mix_weight_down"]
        if inject:
            names.append("block_inject_weight")
        self.down = weights.linear(prefix, *names)
        self.padded = None
        if getattr(api, "pad_hc", False) and len(self.down) % 16:
            self.padded = F.pad(self.down, (0, 0, 0, -len(self.down) % 16))
        self.up = weights.linear(prefix, "input_mix_weight_up")
        if (self.up.size(0) != self.n * self.h or
                self.down.shape != (self.up.size(1) + (self.n if inject else 0), self.n * self.h)):
            raise ValueError("invalid hyper-connection projection shape")
        self.inject = inject
        self.quantized = None
        self.up_mix = False
        if getattr(api, "fp8_hc", False):
            from gate_math import QuantizedHC
            from numerics import enabled
            packed = self.down if self.padded is None else self.padded
            if not QuantizedHC.supports(packed, self.up, self.n):
                return
            self.up_mix = enabled("OKTIN_Q4_HC_UP_MIX")
            self.quantized = QuantizedHC(packed, self.up)
            # Only the row count and projection identity are used after packing.
            # Keep views of the packed matrices instead of three BF16 allocations.
            self.down = self.quantized.w[:len(self.down)]
            self.padded = self.quantized.w if self.padded is not None else None
            self.up = self.quantized.u

    def bulk(self, x, block=None, scale=None):
        if self.quantized is None:
            if block is not None:
                x = self.combine(x, block, scale)
            mixed, injection = self(x)
            return x, mixed, injection
        from gate_math import activate
        from hc_step import prepare, reduce_streams
        from vllm._custom_ops import cutlass_scaled_mm

        x, norm, q, scales = prepare(x, self.gain, self.eps, block, scale)
        p = self.quantized
        raw = cutlass_scaled_mm(q, p.w.T, scale_a=scales, scale_b=p.ws.T, out_dtype=x.dtype)
        low, injection = activate(raw[:, :len(self.down)], self.n)
        if self.up_mix:
            from hc_step import project_streams
            return x, project_streams(x, self.gain, norm, low, p), injection
        gate = p.up(low)
        return x, reduce_streams(x, self.gain, norm, gate), injection

    def _project(self, x, weight):
        if getattr(self, "quantized", None) is not None:
            return self.quantized.up(x) if weight is self.up else self.quantized.down(x)
        if self.api.fixed_hc and len(x) > 8:
            return fixed_panel(x, weight)
        if weight is self.up:
            return F.linear(x, weight)
        return project(self.api, x, weight)

    def normalize(self, x):
        if not self.fp32_gates:
            return stream_norm(self.api, x, self.gain, self.eps)
        if x.is_cuda:
            from gate_math import stream_rms
            return stream_rms(x.contiguous(), self.gain, self.eps)
        y = F.rms_norm(x.float(), (self.h,), eps=self.eps)
        return torch.addcmul(y, y, self.gain.float()).to(x.dtype)

    def combine(self, x, block, scale):
        if not self.fp32_gates:
            return x + block.unsqueeze(1) * scale
        if x.is_cuda:
            from gate_math import combine
            return combine(x.contiguous(), block.contiguous(), scale)
        return torch.addcmul(x.float(), block[:, None].float(), scale).to(x.dtype)

    def activate(self, low):
        if self.fp32_gates and low.is_cuda and self.inject:
            from gate_math import activate
            return activate(low, self.n)
        dtype = low.dtype
        low = (low.float() if self.fp32_gates else low) / self.n
        scale = None
        if self.inject:
            low, scale = low.split([self.up.size(1), self.n], -1)
            scale = (2 * scale.sigmoid()).unsqueeze(-1)
        return F.silu(low).to(dtype), scale

    def __call__(self, x):
        if x.shape[1:] != (self.n, self.h) or x.dtype != torch.bfloat16:
            raise ValueError("expected BF16 hyper-connection streams")
        streams = self.normalize(x)
        down = self.padded if len(x) > 8 and getattr(self, "padded", None) is not None else self.down
        low, scale = self.activate(self._project(streams.flatten(1), down)[:, :len(self.down)])
        gate = self._project(low, self.up).contiguous()
        if self.fp32_gates:
            if x.is_cuda:
                from gate_math import mix
                return mix(streams, gate), scale
            return (streams.float() * gate.float().sigmoid().view_as(x)).mean(1).to(x.dtype), scale
        mixed = x.new_empty((len(x), self.h))
        rc = self.api.oktin_q4_hc_mix(streams.data_ptr(), gate.data_ptr(), mixed.data_ptr(),
                                     len(x), self.n, self.h, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"CUDA stream mixing failed ({rc})")
        return mixed, scale


class Lexical:
    """Gather only the active hashed rows from the sharded FP8 PLE table."""
    def __init__(self, weights, prefix, c, api):
        self.api = api
        self.c = c
        e = prefix + "ple_embedding."
        self.mult = weights.cuda(e + "layer_multipliers")
        self.offset = weights.cuda(e + "ngram_heads_offsets")
        self.sizes = weights.cuda(e + "ngram_heads_vocab_sizes")
        self.eos = c.eos_token_id if isinstance(c.eos_token_id, int) else c.eos_token_id[0]
        self.prev = self.mult.new_full((c.ngram_size - 1,), self.eos)
        self.gain = [1 + weights.cuda(prefix + "norm_" + name + ".weight").float().view(c.hc_count, -1)
                     for name in ("key", "query", "conv")]
        self.conv = Conv(weights.cuda(prefix + "conv1d.weight"), c.ngram_size)
        self.conv.round_ple_sum = enabled("OKTIN_Q4_PLE_BF16_SILU")
        self.kv = weights.linear(prefix, "key_proj", "value_proj")
        e += "ngram_embedding."
        self.scale = weights.cuda(e + "weight_scale")
        self._load(weights, e)

    def _load(self, weights, prefix):
        parts = self.c.split_ngram_parts
        shards = [weights.get(prefix + f"shard_{i}.weight") for i in range(parts)]
        height = sum(len(s) for s in shards)
        width = self.c.ple_embed_dim // self.sizes.numel()
        if int((self.offset + self.sizes).max()) > height or int(self.sizes.min()) <= 0:
            raise ValueError("invalid PLE vocabulary")
        if any(s.dtype != torch.float8_e4m3fn or s.shape[1:] != (width,) for s in shards):
            raise ValueError("expected FP8 PLE shards")
        self.mapped = enabled("OKTIN_Q4_MAPPED_PLE")
        if self.mapped:
            from ple_rows import MappedRows
            self.data = MappedRows.from_checkpoint([s.view(torch.uint8) for s in shards])
            return
        self.data = torch.empty((height, width), device="cuda", dtype=torch.uint8)
        start = 0
        for shard in shards:
            self.data[start:start + len(shard)].copy_(shard.view(torch.uint8))
            start += len(shard)

    def reset(self):
        self.conv.history.zero_()
        self.prev.fill_(self.eos)

    def _rows(self, ids, rewind):
        history = append_history(self.prev, ids, rewind)
        mixed = self.mult[0] * ids
        codes = []
        visible = torch.ones_like(ids, dtype=torch.bool)
        for i in range(1, len(self.mult)):
            shifted = history[len(self.prev) - i:len(self.prev) - i + len(ids)]
            visible &= shifted != self.eos
            mixed = mixed ^ (self.mult[i] * shifted.masked_fill(~visible, self.eos))
            codes.append(mixed)
        indices = torch.stack(codes, dim=-1).repeat_interleave(self.c.heads_per_ngram, dim=1)
        return indices.remainder(self.sizes) + self.offset

    def __call__(self, x, ids, rewind=None):
        c = self.c
        rows = self._rows(ids, rewind)
        emb = self.data.index_select(0, rows.flatten()).view(torch.float8_e4m3fn)
        emb = (emb.float() * self.scale).to(x.dtype).view(len(ids), -1)
        key, val = F.linear(emb, self.kv).view(len(x), c.hc_count + 1, -1).split((c.hc_count, 1), 1)
        k = stream_norm(self.api, key, self.gain[0], c.rms_norm_eps)
        q = stream_norm(self.api, x, self.gain[1], c.rms_norm_eps)
        dot = (k * q).sum(-1, keepdim=True) / math.sqrt(c.hidden_size)
        gated = (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid() * val
        source = stream_norm(self.api, gated, self.gain[2], c.rms_norm_eps).flatten(1)
        if (getattr(self.api, "prefill_io", False) and rewind is None and 512 <= len(x) <= 4096
                and self.conv.step == 3 and self.conv.w.shape == (4, source.size(1)) and source.size(1) % 512 == 0
                and self.conv.w.dtype == x.dtype and x.is_contiguous() and gated.is_contiguous()):
            from prefill_io import ple_update
            return ple_update(x, gated, source, self.conv)
        conv = self.conv(source, rewind)
        return x + (gated + conv.view_as(gated))


class _GatedMLP:
    def _activation(self, both):
        if self.fp32_gates and both.is_cuda and both.is_contiguous() and both.size(1) % 256 == 0:
            from gate_math import swiglu
            return swiglu(both)
        gate, up = both.chunk(2, -1)
        if self.fp32_gates:
            return (F.silu(gate.float()) * up.float()).to(both.dtype)
        return F.silu(gate) * up


class DenseMLP(_GatedMLP):
    """BF16 feed-forward blocks at the checkpoint's non-routed layers."""
    def __init__(self, weights, prefix, c, api):
        self.fp32_gates = getattr(api, "fp32_gates", False)
        self.up = weights.linear(prefix, "gate_proj", "up_proj")
        self.down = weights.linear(prefix, "down_proj")
        if (self.up.shape != (2 * c.intermediate_size, c.hidden_size)
                or self.down.shape != (c.hidden_size, c.intermediate_size)):
            raise ValueError(f"dense MLP projection shape mismatch in {prefix}")

    def __call__(self, x):
        return F.linear(self._activation(F.linear(x, self.up)), self.down)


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


class MoE(_GatedMLP):
    def __init__(self, weights, prefix, c, api, experts=None):
        self.experts = Experts(weights, prefix, c, api) if experts is None else experts
        self.k = c.num_experts_per_tok
        self.cutlass = experts is None and getattr(api, "cutlass_moe", False) and self.experts.mode == "w4a4"
        # The BF16 draft supplies its own experts without grouped prefill.
        self.align_tail = api.moe_tail and getattr(self.experts, "prefill", False) and self.k == 8
        self.renorm = getattr(c, "norm_topk_prob", True)
        self.prefill_io = experts is None and getattr(api, "prefill_io", False)
        self.split_router = getattr(api, "split_router", False)
        self.fp32_gates = getattr(api, "fp32_gates", False)
        self.has_shared = (getattr(c, "shared_expert_intermediate_size", 1) or 0) > 0
        self.defer_shared = self.cutlass and self.has_shared and self.fp32_gates
        if not self.has_shared:
            self.router = weights.linear(prefix, "gate")
            return
        self.router = weights.linear(prefix, "gate", "shared_expert_gate")
        self.up = weights.linear(prefix + "shared_expert.", "gate_proj", "up_proj")
        self.down = weights.linear(prefix + "shared_expert.", "down_proj")
        if experts is None and (getattr(api, "fp8_shared", False) or getattr(c, "side_fp8", False)):
            self.up = BlockFP8(self.up)
            self.down = BlockFP8(self.down)

    def _cutlass_forward(self, x, hc):
        # Keep the actual row count. Padding one BF16 row to eight changes
        # the GEMM reduction and can replace the last selected expert.
        router = self.router[:-1] if self.has_shared else self.router
        logits = F.linear(x, router)
        from w4a4 import cutlass_route, cutlass_shared
        probs, ids = cutlass_route(logits, self.k, self.renorm)
        routed = self.experts(x, ids, probs)
        if not self.has_shared:
            return routed
        gate = F.linear(x, self.router[-1:])
        shared = cutlass_shared(x, self.up, self.down)
        if hc is not None:
            from gate_math import combine
            residual, scale = hc
            return combine(residual.contiguous(), routed, scale, shared, gate)
        return torch.addcmul(routed.float(), shared.float(), gate.float().sigmoid()).to(x.dtype)

    def __call__(self, x, *, hc=None, prompt_lengths=None):
        if self.cutlass:
            return self._cutlass_forward(x, hc)
        n = len(x)
        if self.align_tail and 8 < n < 1024:
            # At 1024 rows the router follows the full block's reduction on Thor.
            # Grouped W4A32 starts at 512. The rows are independent, so discard
            # padding here before updating any recurrent state or KV cache.
            rows = F.pad(x, (0, 0, 0, 1024 - n))
            x = rows[:max(n, 512)]
        else:
            # Use the same projection geometry for every short verification width.
            rows = F.pad(x, (0, 0, 0, 8 - n)) if n < 8 else x
        if not self.has_shared:
            logits = F.linear(rows, self.router)[:len(x)]
        elif self.split_router:
            # On Thor the extra output column changes the BF16 reduction
            # for the entire router, including the eighth expert's logit.
            if prompt_lengths is not None and not self.align_tail:
                logits = prompt_linear(x, self.router[:-1], prompt_lengths, 8)
                shared_gate = prompt_linear(x, self.router[-1:], prompt_lengths, 8)
            else:
                logits = F.linear(rows, self.router[:-1])[:len(x)]
                shared_gate = F.linear(rows, self.router[-1:])[:len(x)]
        else:
            both = F.linear(rows, self.router)[:len(x)]
            logits, shared_gate = both[:, :-1], both[:, -1:]
        probs, ids = select_experts(logits, self.k, self.renorm, stable=self.fp32_gates)
        routed = self.experts(x, ids, probs)
        if not self.has_shared:
            return routed[:n] if n < len(x) else routed
        if isinstance(self.up, BlockFP8):
            shared = self.down(self._activation(self.up(x)))
        else:
            up = (prompt_linear(x, self.up, prompt_lengths)
                  if prompt_lengths is not None and not self.align_tail else F.linear(x, self.up))
            shared = F.linear(self._activation(up), self.down)
        if (self.prefill_io and (512 <= n <= 4096 or 1 <= n <= 8) and routed.size(1) % 512 == 0
                and routed.is_contiguous() and shared.is_contiguous() and routed.dtype == torch.bfloat16):
            from prefill_io import add_shared
            out = add_shared(routed, shared, shared_gate.sigmoid())
        else:
            out = routed + shared_gate.sigmoid() * shared
        return out[:n] if n < len(x) else out


class Layer:
    def __init__(self, weights, c, i, api, positions):
        prefix = f"layers.{i}."
        self.ple = Lexical(weights, prefix + "ple.", c, api) if i + 1 in c.ple_layer_ids else None
        self.a = Mixer(weights, prefix + "attn_hyper_connection.", c, api)
        self.b = Mixer(weights, prefix + "mlp_hyper_connection.", c, api)
        if c.layer_types[i] == "linear_attention":
            self.attn = Delta(weights, prefix + "linear_attn.", c, api)
        else:
            self.attn = Attention(weights, prefix + "self_attn.", c, positions, api)
        mlp = MoE if c.moe_layers[i] else DenseMLP
        self.mlp = mlp(weights, prefix + "mlp.", c, api)

    def reset(self):
        self.attn.reset()
        if self.ple:
            self.ple.reset()

    def bulk(self, carry, ids, pos, angles, limit, indexed, capture, kv_only=False):
        # Combine at the *next* mixer so that its RMS and quantization can use
        # the rounded residual while it is still in registers. PLE consumes it first.
        x, block, scale = carry
        if self.ple:
            if block is not None:
                x = self.a.combine(x, block, scale)
            x = self.ple(x, ids, None)
            block = scale = None
        x, mixed, scale = self.a.bulk(x, block, scale)
        if kv_only:
            self.attn.append_only(mixed, pos, angles)
            return None
        if capture is not None:
            capture.append(mixed)
        out = self.attn(mixed, pos, angles, limit, indexed)
        x, mixed, scale = self.b.bulk(x, out, scale)
        return x, self.mlp(mixed), scale

    def __call__(self, x, ids, pos, angles, limit, indexed=True, capture=None, rewind=None):
        if self.ple:
            x = self.ple(x, ids, rewind)
        mixed, scale = self.a(x)
        if capture is not None:
            capture.append(mixed)
        x = self.a.combine(x, self.attn(mixed, pos, angles, limit, indexed, rewind=rewind), scale)
        mixed, scale = self.b(x)
        if getattr(self.mlp, "defer_shared", False):
            return self.mlp(mixed, hc=(x, scale))
        return self.b.combine(x, self.mlp(mixed), scale)


class Model:
    def __init__(self, root, c, api):
        from screened import ScreenedHead

        self.api = api
        self.c = c
        self.positions = Positions(c)
        with Weights(root) as w:
            self.embed = w.cuda("embed_tokens.weight")
            self.head = self.embed if c.tie_word_embeddings else w.cuda("lm_head.weight")
            self.screened_head = ScreenedHead.from_environment(api, self.head)
            self.mixer = Mixer(w, "hyper_connection_mixer.", c, api, inject=False)
            self.layers = []
            for i in range(c.num_hidden_layers):
                self.layers.append(Layer(w, c, i, api, self.positions))
                if i % 4 == 3:
                    print(f"loaded {i + 1}/{c.num_hidden_layers} layers", flush=True)
        self.cache_only = (getattr(api, "prefill_io", False) and api.hc_step
                           and isinstance(self.layers[-1].attn, Attention))

    def reset(self):
        for layer in self.layers:
            layer.reset()

    def prefix_states(self):
        # KV, raw index keys and completed pools are append-only until a miss.
        for layer in self.layers:
            if isinstance(layer.attn, Delta):
                yield layer.attn.state
                yield layer.attn.conv.history
            if layer.ple:
                yield layer.ple.prev
                yield layer.ple.conv.history

    def delta_states(self):
        for layer in self.layers:
            if isinstance(layer.attn, Delta):
                yield layer.attn.state

    def __call__(self, ids, pos, limit, indexed=True, layers=None, verify=False, rewind=None, *, kv_only=False):
        if kv_only and (not self.cache_only or not indexed or verify or rewind is not None or layers is not None):
            raise ValueError("state-only calls require indexed prefill without layer capture")
        angles = self.positions.angles(pos)
        x = self.embed.index_select(0, ids)[:, None].expand(-1, self.c.hc_count, -1)
        aux = []
        bulk = (getattr(self.api, "hc_step", False) and rewind is None and 512 <= len(ids) <= 4096
                and len(ids) % 16 == 0)
        if bulk:
            carry = x, None, None
        for i, layer in enumerate(self.layers):
            capture = aux if layers and i in layers else None
            if bulk:
                carry = layer.bulk(carry, ids, pos, angles, limit, indexed, capture,
                                   kv_only=kv_only and i == len(self.layers) - 1)
            else:
                x = layer(x, ids, pos, angles, limit, indexed, capture, rewind)
        if kv_only:
            return None
        if bulk:
            x = self.layers[-1].b.combine(*carry)
        mixed, _ = self.mixer(x if verify else x[-1:])
        fp32 = indexed and self.api.indexed_fp32_head
        if layers is not None and self.screened_head is not None:
            logits = self.screened_head.masked_logits(mixed, fp32=fp32)
        else:
            logits = project(self.api, mixed, self.head, fp32=fp32)
        if layers is None:
            return logits.float() if verify else logits.float()[0]
        return logits.argmax(-1), torch.cat(aux, -1) if layers else x
