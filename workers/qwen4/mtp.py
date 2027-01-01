"""One-token proposals from the optional BF16 Qwen4 MTP checkpoint layer."""
from copy import copy

import torch
import torch.nn.functional as F

from attention import Attention, norm
from model import Mixer, MoE
from weights import Weights, project


def _bf16(weights, key, shape):
    tensor = weights.get(key)
    if tensor.dtype != torch.bfloat16 or tensor.shape != shape:
        raise ValueError(f"expected BF16 {shape} at mtp.{key}")
    return tensor.cuda()


class _Experts:
    """Only the final MTP row needs a routed output."""
    def __init__(self, weights, prefix, c):
        n, h, m = c.num_experts, c.hidden_size, c.moe_intermediate_size
        self.gate_up = _bf16(weights, prefix + "gate_up_proj", (n, 2 * m, h))
        self.down = _bf16(weights, prefix + "down_proj", (n, h, m))

    def __call__(self, x, ids, probs):
        routes = ids[0]
        inputs = x.unsqueeze(-1).expand(len(routes), -1, -1)
        gate, up = torch.bmm(self.gate_up.index_select(0, routes), inputs).chunk(2, 1)
        out = torch.bmm(self.down.index_select(0, routes), F.silu(gate) * up)
        return (probs @ out.squeeze(-1).float()).to(x.dtype)


class Mtp:
    width = 1
    layers = ()  # Use target hyper-connection streams before the final mixer.

    def __init__(self, root, model, api):
        c = copy(model.c)
        c.side_fp8 = False  # Online conversion applies to the target only.
        c.fp8_kv = False
        self.api = api
        if getattr(c, "mtp_num_hidden_layers", 0) != 1:
            raise ValueError("MTP requires exactly one checkpoint prediction layer")
        # The target may serve longer requests with indexed attention.
        c.context = min(c.context, c.indexer_budget)
        self.c, self.positions = c, model.positions
        self.embed, self.head = model.embed, model.head
        h = c.hidden_size
        with Weights(root) as w:
            w.prefix = "mtp."
            self.embed_gain = 1 + _bf16(w, "pre_fc_norm_embedding.weight", (h,)).float()
            self.hidden_gain = 1 + _bf16(w, "pre_fc_norm_hidden.weight", (c.hc_count * h,)).float()
            self.fc_embed = _bf16(w, "fc_embedding.weight", (h, h))
            self.fc_hidden = _bf16(w, "fc_hidden.weight", (h, h))
            prefix = "layers.0."
            self.a = Mixer(w, prefix + "attn_hyper_connection.", c, api)
            self.attn = Attention(w, prefix + "self_attn.", c, self.positions, api)
            self.b = Mixer(w, prefix + "mlp_hyper_connection.", c, api)
            experts = _Experts(w, prefix + "mlp.experts.", c)
            self.mlp = MoE(w, prefix + "mlp.", c, api, experts=experts)
            self.mixer = Mixer(w, "hyper_connection_mixer.", c, api, inject=False)

    def _attention(self, hidden, ids, start):
        eps = self.c.rms_norm_eps
        emb = self.embed.index_select(0, ids)
        # The hidden RMS spans all streams together, before the per-stream FC.
        h = norm(hidden.flatten(1), self.hidden_gain, eps).view_as(hidden)
        x = F.linear(h, self.fc_hidden)
        x.add_(F.linear(norm(emb, self.embed_gain, eps), self.fc_embed)[:, None, :])
        end = start + len(ids)
        pos = self.positions.ids[start:end]
        mixed, scale = self.a(x)
        y = self.attn(mixed, pos, self.positions.angles(pos), end, indexed=False)
        return self.a.combine(x[-1:], y[-1:], scale[-1:])

    def propose(self, hidden, ids, start):
        """Pair target rows with shifted accepted IDs ending in the anchor token.

        A new request starts at zero and overwrites all visible KV positions.
        Return one CUDA int64 ID for verification by the target.
        """
        c = self.c
        if ids.ndim != 1 or ids.dtype != torch.long or ids.device != self.embed.device:
            raise ValueError("expected 1-D CUDA int64 MTP token IDs")
        if (hidden.shape != (len(ids), c.hc_count, c.hidden_size)
                or hidden.dtype != torch.bfloat16 or hidden.device != ids.device):
            raise ValueError("expected BF16 target streams matching the MTP token IDs")
        if start < 0 or not len(ids) or start + len(ids) > c.context:
            raise ValueError("MTP span outside dense attention context")

        # Bound prefill temporaries. Earlier chunks only populate the KV cache.
        for offset in range(0, len(ids), 128):
            rows = slice(offset, offset + 128)
            x = self._attention(hidden[rows], ids[rows], start + offset)
        mixed, scale = self.b(x)
        x = self.b.combine(x, self.mlp(mixed), scale)
        mixed, _ = self.mixer(x)
        return project(self.api, mixed, self.head).argmax(dim=-1)
