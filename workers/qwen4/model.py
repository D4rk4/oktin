"""Text-only Qwen4-MoE. PyTorch owns the BF16 graph, Oktin the routed MLP and GDN."""
import math

import torch
import torch.nn.functional as F

from attention import Attention, Conv, Delta, Positions, append_history, stream_norm
from projections import fixed_panel
from weights import Experts, Weights, project


def select_experts(logits, k, renorm):
    # Keep checkpoint precision for logits and FP32 for the softmax and expert sum.
    values, ids = logits.float().softmax(-1).topk(k)
    if renorm:
        values = values / values.sum(-1, keepdim=True)
    return values, ids


class Mixer:
    def __init__(self, weights, prefix, c, api, inject=True):
        self.api = api
        self.h, self.n, self.eps = c.hidden_size, c.hc_count, c.rms_norm_eps
        self.gain = (1 + weights.cuda(prefix + "hc_norm.weight").float()).view(self.n, self.h).contiguous()
        names = ["input_mix_weight_down"]
        if inject:
            names.append("block_inject_weight")
        self.down = weights.linear(prefix, *names)
        self.up = weights.linear(prefix, "input_mix_weight_up")
        if self.up.size(0) != self.n * self.h:
            raise ValueError("invalid hyper-connection output width")
        self.inject = inject

    def _project(self, x, weight):
        if self.api.fixed_hc and len(x) > 8:
            return fixed_panel(x, weight)
        if weight is self.up:
            return F.linear(x, weight)
        return project(self.api, x, weight)

    def __call__(self, x):
        if x.shape[1:] != (self.n, self.h) or x.dtype != torch.bfloat16:
            raise ValueError("expected BF16 hyper-connection streams")
        streams = stream_norm(self.api, x, self.gain, self.eps)
        low = self._project(streams.flatten(1), self.down) / self.n
        scale = None
        if self.inject:
            low, scale = low.split([self.up.size(1), self.n], -1)
            scale = (2 * scale.sigmoid()).unsqueeze(-1)
        gate = self._project(F.silu(low), self.up).contiguous()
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
        self.data = torch.empty((height, width), device="cuda", dtype=torch.uint8)
        start = 0
        for shard in shards:
            if shard.dtype != torch.float8_e4m3fn or shard.shape[1:] != (width,):
                raise ValueError("expected FP8 PLE shards")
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
        conv = self.conv(stream_norm(self.api, gated, self.gain[2], c.rms_norm_eps).flatten(1), rewind)
        return x + (gated + conv.view_as(gated))


class MoE:
    def __init__(self, weights, prefix, c, api, experts=None):
        self.experts = Experts(weights, prefix, c, api) if experts is None else experts
        self.k = c.num_experts_per_tok
        # The BF16 draft supplies its own experts without grouped prefill.
        self.align_tail = api.moe_tail and getattr(self.experts, "prefill", False) and self.k == 8
        self.renorm = getattr(c, "norm_topk_prob", True)
        self.router = weights.linear(prefix, "gate", "shared_expert_gate")
        self.up = weights.linear(prefix + "shared_expert.", "gate_proj", "up_proj")
        self.down = weights.linear(prefix + "shared_expert.", "down_proj")

    def __call__(self, x):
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
        logits = F.linear(rows, self.router)[:len(x)]
        probs, ids = select_experts(logits[:, :-1], self.k, self.renorm)
        routed = self.experts(x, ids, probs)
        gate, up = F.linear(x, self.up).chunk(2, -1)
        shared = F.linear(F.silu(gate) * up, self.down)
        out = routed + logits[:, -1:].sigmoid() * shared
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
        self.mlp = MoE(weights, prefix + "mlp.", c, api)

    def reset(self):
        self.attn.reset()
        if self.ple:
            self.ple.reset()

    def __call__(self, x, ids, pos, angles, limit, indexed=True, capture=None, rewind=None):
        if self.ple:
            x = self.ple(x, ids, rewind)
        mixed, scale = self.a(x)
        if capture is not None:
            capture.append(mixed)
        x = x + self.attn(mixed, pos, angles, limit, indexed, rewind=rewind).unsqueeze(1) * scale
        mixed, scale = self.b(x)
        return x + self.mlp(mixed).unsqueeze(1) * scale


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

    def __call__(self, ids, pos, limit, indexed=True, layers=None, verify=False, rewind=None):
        angles = self.positions.angles(pos)
        x = self.embed.index_select(0, ids)[:, None].expand(-1, self.c.hc_count, -1)
        aux = []
        for i, layer in enumerate(self.layers):
            capture = aux if layers and i in layers else None
            x = layer(x, ids, pos, angles, limit, indexed, capture, rewind)
        mixed, _ = self.mixer(x if verify else x[-1:])
        fp32 = indexed and self.api.indexed_fp32_head
        if layers is not None and self.screened_head is not None:
            logits = self.screened_head.masked_logits(mixed, fp32=fp32)
        else:
            logits = project(self.api, mixed, self.head, fp32=fp32)
        if layers is None:
            return logits.float() if verify else logits.float()[0]
        return logits.argmax(-1), torch.cat(aux, -1) if layers else x
