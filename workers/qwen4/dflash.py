"""DFlash2 proposals for Qwen4. Only the target may commit generated tokens."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open

from attention import norm, rotary
from numerics import enabled
from projections import BlockFP8
from screened import int8_scores, pack_head, quantize_rows
from weights import project


def confident_prefix(tokens, probabilities, *, cutoff=0.15):
    """Stop when the greedy path through the selector becomes unlikely."""
    # The selector normalizes over its shortlist. This is a cost heuristic only.
    # The target still verifies every token. Always try at least one successor.
    confidence = 1.0
    for i, probability in enumerate(probabilities.tolist()):
        confidence *= probability
        if confidence < cutoff:
            return tokens[:max(1, i)]
    return tokens


class DynamicConv:
    """Two causal taps, with the same normalized input predicting both kernels."""
    def __init__(self, read, prefix, h, group):
        self.groups = h // group
        self.base = read(prefix + "base_kernel", 2, 2, h).view(2, 2, self.groups, group)
        self.proj = read(prefix + "kernel_projection.weight", 4 * self.groups, h)

    def kernels(self, u):
        delta = F.linear(u, self.proj).view(len(u), 2, 2, self.groups, 1)
        return (self.base + delta).flatten(-2).unbind(1)

    @staticmethod
    def apply(x, kernel):
        y = kernel[:, 0] * x
        y[1:] += kernel[1:, 1] * x[:-1]
        return y


class DraftLayer:
    def __init__(self, read, i, c, capacity, *, fp8=False):
        prefix = f"layers.{i}."
        h, m, d = c.hidden_size, c.intermediate_size, c.head_dim
        self.eps, self.d = c.rms_norm_eps, d
        self.nq, self.nk = c.num_attention_heads, c.num_key_value_heads
        self.input_norm = read(prefix + "input_layernorm.weight", h)
        self.post_norm = read(prefix + "post_attention_layernorm.weight", h)
        group = c.dflash_config["conv_group_size"]
        self.attn_conv = DynamicConv(read, prefix + "attention_conv.", h, group)
        self.mlp_conv = DynamicConv(read, prefix + "mlp_conv.", h, group)
        a = prefix + "self_attn."
        self.q = read(a + "q_proj.weight", self.nq * d, h)
        self.kv = torch.cat([read(a + name + "_proj.weight", self.nk * d, h) for name in ("k", "v")])
        self.o = read(a + "o_proj.weight", h, self.nq * d)
        self.q_norm = read(a + "q_norm.weight", d)
        self.k_norm = read(a + "k_norm.weight", d)
        self.keys, self.values = self.kv.new_empty((2, capacity, self.nk, d))
        mlp = prefix + "mlp."
        self.up = torch.cat([read(mlp + name + "_proj.weight", m, h) for name in ("gate", "up")])
        self.down = read(mlp + "down_proj.weight", h, m)
        self.fp8 = fp8
        self.fused = (fp8 and enabled("OKTIN_Q4_DRAFT_FUSED")
                      and h == 2048 and m % 256 == 0
                      and self.input_norm.is_contiguous() and self.post_norm.is_contiguous()
                      and self.attn_conv.base.is_contiguous() and self.mlp_conv.base.is_contiguous())
        self.ring = (fp8 and enabled("OKTIN_Q4_DRAFT_RING")
                     and (self.nq, self.nk, d) == (16, 2, 128))
        if fp8:
            self.q, self.o = BlockFP8(self.q), BlockFP8(self.o)
            self.up, self.down = BlockFP8(self.up), BlockFP8(self.down)

    def linear(self, x, weight):
        return weight(x.contiguous()) if self.fp8 else F.linear(x, weight)

    def attention(self, x, context, rows, view, angles, mask):
        # The next proposal replaces speculative slots with accepted target features.
        kv = F.linear(torch.cat((context, x)), self.kv).view(-1, 2, self.nk, self.d)
        k, v = kv.unbind(1)
        q = self.linear(x, self.q).view(-1, self.nq, self.d)
        tail = angles[0][-len(x):], angles[1][-len(x):]
        if self.ring and 9 <= len(k) <= 16 and q.shape == (8, 16, 128):
            from draft_ring import rotate
            k = rotate(k, self.k_norm, angles, self.eps)
            q = rotate(q, self.q_norm, tail, self.eps)
        else:
            k = rotary(norm(k, self.k_norm, self.eps), angles)
            q = rotary(norm(q, self.q_norm, self.eps), tail)
        self.keys.index_copy_(0, rows, k)
        self.values.index_copy_(0, rows, v)
        if self.fp8:
            if (self.ring and isinstance(view, torch.Tensor) and q.shape == (8, 16, 128)
                    and q.is_contiguous() and view.is_contiguous() and mask.is_contiguous()
                    and mask.shape == (8, len(view))):
                from draft_ring import attend
                return self.linear(attend(q, self.keys, self.values, view, mask), self.o)
            from draft_speed import folded_attention
            return self.linear(folded_attention(q, self.keys[view], self.values[view], mask), self.o)
        y = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None], self.keys[view].transpose(0, 1)[None],
            self.values[view].transpose(0, 1)[None], attn_mask=mask, enable_gqa=True)
        return F.linear(y[0].transpose(0, 1).reshape(len(x), -1), self.o)

    def __call__(self, x, context, rows, view, angles, mask):
        if self.fused and x.shape == (8, 2048) and x.is_contiguous():
            from draft_fused import layer
            return layer(self, x, context, rows, view, angles, mask)
        u = norm(x, self.input_norm, self.eps)
        before, after = self.attn_conv.kernels(u)
        y = self.attention(DynamicConv.apply(u, before), context, rows, view, angles, mask)
        x = x + DynamicConv.apply(y, after)
        u = norm(x, self.post_norm, self.eps)
        before, after = self.mlp_conv.kernels(u)
        gate, up = self.linear(DynamicConv.apply(u, before), self.up).chunk(2, -1)
        y = self.linear(F.silu(gate) * up, self.down)
        return x + DynamicConv.apply(y, after)


class DFlash:
    def __init__(self, path: Path, model):
        c = SimpleNamespace(**json.loads((path / "config.json").read_text()))
        if c.architectures != ["DFlash2DraftModel"] or not c.is_causal or c.use_gemma_norm:
            raise ValueError("expected a causal DFlash2DraftModel with ordinary RMSNorm")
        d = c.dflash_config
        h, vocab = c.hidden_size, c.vocab_size
        self.width = d["block_size"] - 1
        self.layers = tuple(i + 1 for i in d["target_layer_ids"])
        if (not self.layers or tuple(sorted(set(self.layers))) != self.layers or
                self.layers[0] < 1 or self.layers[-1] >= model.c.num_hidden_layers):
            raise ValueError("invalid DFlash2 target layers")
        if (h != model.c.hidden_size or vocab != model.c.vocab_size or c.draft_vocab_size != vocab
                or model.embed.shape != (vocab, h) or model.head.shape != (vocab, h)
                or not 0 <= d["mask_token_id"] < vocab or self.width != 7
                or d["conv_kernel_size"] != 2 or h % d["conv_group_size"]
                or c.num_attention_heads % c.num_key_value_heads or c.head_dim % 2):
            raise ValueError("incompatible DFlash2 target or draft dimensions")
        self.embed, self.head, self.eps = model.embed, model.head, c.rms_norm_eps
        self.api = model.api
        self.window, self.k = c.sliding_window, d["selector_top_k"]
        if not isinstance(self.window, int) or self.window < 2:
            raise ValueError("DFlash2 requires a causal sliding window")
        maximum = getattr(c, "max_position_embeddings", None)
        self.indexed = (type(maximum) is int and maximum > 0
                        and getattr(c, "use_sliding_window", True)
                        and getattr(c, "layer_types", None) == ["sliding_attention"] * c.num_hidden_layers)
        self.limit = min(model.c.context, maximum if self.indexed else model.c.indexer_budget)
        # On Thor an extra verification position costs about 2.1 ms. The
        # shortlist overestimates acceptance, so cut low-value suffixes early.
        self.cutoff = 0.25 if self.api.thor and h == 2048 and self.k == 16 else 0.15
        self.screen = None
        if (self.api.thor and h == 2048 and vocab >= 64 and vocab % 16 == 0
                and self.k <= 64 and hasattr(self.api, "oktin_q4_draft_scores")):
            # Share the INT8 table when the target also screens its vocabulary.
            target = getattr(model, "screened_head", None)
            self.screen = target.table if target is not None else pack_head(self.head)
        self.recent = None
        if enabled("OKTIN_Q4_DRAFT_RECENT"):
            if self.screen is None:
                raise ValueError("the recent draft table requires the Thor INT8 candidate path")
            from draft_speed import RecentTable
            # Only the optional draft shortlist is narrower. A high token ID
            # can still enter the ring via the prompt or a target decision.
            base = 98304 if enabled("OKTIN_Q4_DRAFT_COMPACT") else 131072
            self.recent = RecentTable(self.screen, base=base)
        fp8 = enabled("OKTIN_Q4_FP8_DRAFT")
        if fp8 and not self.api.thor:
            raise ValueError("block FP8 DFlash2 requires Thor")
        # A verify block can reject any suffix. Reserve all speculative slots
        # beyond the anchor's visible past, so they cannot overwrite live KV.
        past = min(self.limit, self.window - 1)
        self.capacity = past + self.width + 1
        device = self.embed.device
        with safe_open(path / "model.safetensors", framework="pt", device="cpu") as weights:
            def read(name, *shape):
                w = weights.get_tensor(name)
                if w.dtype != torch.bfloat16 or w.shape != shape:
                    raise ValueError(f"expected DFlash2 BF16 {name} with shape {shape}")
                return w.to(device)

            self.fc = read("fc.weight", h, h * len(self.layers))
            self.hidden_norm = read("hidden_norm.weight", h)
            self.blocks = [DraftLayer(read, i, c, self.capacity, fp8=fp8) for i in range(c.num_hidden_layers)]
            self.final_norm = read("norm.weight", h)
            rank = d["selector_rank"]
            self.pred = read("candidate_selector.predecessor_codebook", vocab, rank)
            self.succ = read("candidate_selector.successor_codebook", vocab, rank)
            self.proj = read("candidate_selector.hidden_projection.weight", rank, h)
        self.masks = torch.full((self.width,), d["mask_token_id"], device=device, dtype=torch.long)
        self.pos = torch.arange(self.limit + self.width + 1, device=device)
        exponents = torch.arange(0, c.head_dim, 2, device=device).float() / c.head_dim
        self.inv_freq = c.rope_theta ** -exponents
        self.angles = self._angles(self.pos) if self.limit <= self.window else None
        self.origin = self.pos.new_zeros(())
        self.reset()

        # A graph covers exactly one accepted length, irrespective of absolute position.
        self.graphs = {}
        self.offsets = self.pos[:self.capacity] - past
        distance = self.pos[:self.width + 1, None] - self.offsets
        self.causal = (distance >= 0) & (distance < self.window)

    def reset(self):
        # The next call sets a fresh left edge before any graph reads the cache.
        self.filled = 0
        if self.recent is not None:
            self.recent.reset()

    def _angles(self, rows):
        phase = rows.float()[:, None, None] * self.inv_freq
        return phase.cos().bfloat16(), phase.sin().bfloat16()

    def candidates(self, h):
        if self.screen is None:
            return project(self.api, h, self.head).topk(self.k)
        if self.recent is None:
            scores = int8_scores(self.api, *quantize_rows(h), self.screen)
            ids = scores.topk(64).indices
        else:
            ids = self.recent.shortlist(self.api, *quantize_rows(h))
        # Both routes return global IDs. Rescore against the original BF16 head.
        rows = self.head.index_select(0, ids.flatten()).view(len(h), 64, -1)
        logits = torch.bmm(h[:, None], rows.transpose(1, 2)).squeeze(1)
        unary, keep = logits.topk(self.k)
        return unary, ids.gather(1, keep)

    def select(self, h, anchor):
        unary, ids = self.candidates(h)
        # Score all adjacent candidate pairs at once. Follow the greedy path on-device.
        parents = torch.cat((anchor.expand(1, self.k), ids[:-1]))
        pred = self.pred.index_select(0, parents.flatten()).view(self.width, self.k, -1)
        succ = self.succ.index_select(0, ids.flatten()).view(self.width, self.k, -1)
        features = pred.float() * F.linear(h, self.proj).float()[:, None]
        scores = torch.bmm(features, succ.float().transpose(1, 2)) + unary.float()[:, None]
        if (enabled("OKTIN_Q4_DRAFT_FUSED") and scores.is_cuda and scores.shape == (7, 16, 16)
                and scores.is_contiguous() and ids.is_contiguous()):
            from draft_fused import walk
            return walk(scores, ids)
        index = anchor.new_zeros(1)
        path = []
        for best in scores.argmax(-1).unbind():
            index = best.index_select(0, index)
            path.append(index)
        path = torch.stack(path)
        # Each chosen predecessor defines the candidates for the next row.
        previous = torch.cat((anchor.new_zeros((1, 1)), path[:-1]))
        selected = scores.gather(1, previous[:, :, None].expand(-1, 1, self.k)).squeeze(1)
        return ids.gather(1, path).flatten(), selected.softmax(-1).amax(1)

    def _block(self, hidden, anchor, rows, view=None):
        context = norm(F.linear(hidden, self.fc), self.hidden_norm, self.eps)
        x = self.embed.index_select(0, torch.cat((anchor, self.masks)))
        if view is None:
            # Graph replay changes the anchor position. Pad only on the left,
            # gathering a valid slot for masked rows, never uninitialized KV.
            absolute = rows[-len(x)] + self.offsets
            mask = self.causal & (absolute >= self.origin)
            view = torch.maximum(absolute, self.origin) % self.capacity
        else:
            absolute = self.pos[view]
            distance = rows[-len(x):, None] - absolute
            mask = (distance >= 0) & (distance < self.window)
            if view.stop > self.capacity:
                view = absolute % self.capacity
        # RoPE and causal distance use absolute positions, only KV wraps.
        angles = (self._angles(rows) if self.angles is None else
                  tuple(table.index_select(0, rows) for table in self.angles))
        slots = rows % self.capacity
        for layer in self.blocks:
            x = layer(x, context, slots, view, angles, mask)
        return self.select(norm(x[1:], self.final_norm, self.eps), anchor)

    def _replay(self, hidden, anchor, rows):
        n = len(hidden)
        if n not in self.graphs:
            # Keep stable graph inputs independent of the verifier's output storage.
            args = (hidden.contiguous().clone(), anchor.clone(), rows.clone())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                result = self._block(*args)
            self.graphs[n] = graph, args, result
        else:
            graph, args, result = self.graphs[n]
            for dst, src in zip(args, (hidden, anchor, rows)):
                dst.copy_(src)
        graph.replay()
        return result

    def propose_graph(self, hidden, ids, start):
        return self.propose(hidden, ids, start, graph=True)

    @torch.inference_mode()
    def propose(self, hidden, ids, start, graph=False):
        end = start + len(ids)
        if (start < 0 or (start and self.filled and start != self.filled)
                or end > self.limit or ids.ndim != 1 or not len(ids)
                or ids.dtype != torch.long or hidden.shape != (len(ids), self.fc.size(1))
                or hidden.dtype != torch.bfloat16 or hidden.device != self.embed.device
                or ids.device != self.embed.device):
            raise ValueError("invalid DFlash2 accepted prefix")
        if not self.filled or not start:
            self.first = start
            self.origin.fill_(start)
        # The first call can already start deep inside a long prompt.
        left = max(self.first, end - self.window + 1)
        if start < left:
            hidden = hidden[left - start:]
            start = left
        stop = end + self.width + 1
        rows = self.pos[start:stop]
        if graph and start and len(hidden) <= self.width + 1:
            result = self._replay(hidden, ids[-1:], rows)
        else:
            result = self._block(hidden, ids[-1:], rows, slice(left, stop))
        self.filled = end
        return confident_prefix(*result, cutoff=self.cutoff)
