"""Qwen4 model adapters for independent grouped prefill and decode slots."""
import math

import torch
import torch.nn.functional as F

from attention import stream_norm
from continuous import segmented


class BatchDelta:
    def __init__(self, attn, slots):
        if (slots < 1 or attn.hk < 1 or attn.hv < 1 or attn.dk < 1 or attn.dv < 1
                or attn.hv % attn.hk or attn.conv.history.shape[0] < 1):
            raise ValueError("invalid recurrent capacity or geometry")
        self.attn = attn
        self.state = attn.state.new_zeros((slots, *attn.state.shape))
        self.history = attn.conv.history.new_zeros((slots, *attn.conv.history.shape))

    def save(self, slot):
        if not 0 <= slot < self.state.shape[0]:
            raise IndexError("recurrent slot out of range")
        self.state[slot].copy_(self.attn.state)
        self.history[slot].copy_(self.attn.conv.history)

    def clear(self, slot):
        if not 0 <= slot < self.state.shape[0]:
            raise IndexError("recurrent slot out of range")
        self.state[slot].zero_()
        self.history[slot].zero_()

    def __call__(self, x, slot_ids, lengths=None):
        batch, time = segmented.shape(x, slot_ids, lengths)
        d = self.attn
        raw, z, a, b = d._inputs(x)
        verify_conv = (getattr(d.conv, "verify_io", False) and time <= 8
                       and raw.dtype == d.conv.w.dtype and raw.is_cuda)
        qkv = segmented.conv(raw, self.history, d.conv.w, d.conv.step, slot_ids, lengths,
                    batch, time, verify_conv)
        verify_gates = (getattr(getattr(d, "api", None), "verify_io", False)
                        and d.fp32_gates and getattr(d, "split_gdn", False)
                        and a.is_cuda and d.hv == 32 and time <= 8
                        and a.stride(1) == b.stride(1) == 1
                        and d.rate.is_contiguous() and d.bias.is_contiguous())
        if verify_gates:
            decay, beta = segmented.short_gates(a, b, d.bias, d.rate)
        else:
            decay = (d.rate * F.softplus(a.float() + d.bias)).exp().contiguous()
            beta = d._beta(b)
        out = segmented.gated_delta(qkv, decay, beta, self.state, slot_ids, lengths,
                                     batch, time, d.hk, d.hv, d.dk, d.dv)
        return segmented.mask_padded(d._output(out, z), lengths, batch, time)


class BatchLexical:
    def __init__(self, ple, slots):
        if slots < 1 or ple.prev.numel() < 1 or ple.conv.history.shape[0] < 1:
            raise ValueError("invalid lexical capacity or history")
        if ple.mult.numel() != ple.c.ngram_size or ple.prev.numel() != ple.c.ngram_size - 1:
            raise ValueError("invalid lexical n-gram geometry")
        self.ple = ple
        self.prev = ple.prev.new_full((slots, *ple.prev.shape), ple.eos)
        self.history = ple.conv.history.new_zeros((slots, *ple.conv.history.shape))

    def save(self, slot):
        if not 0 <= slot < self.prev.shape[0]:
            raise IndexError("lexical slot out of range")
        self.prev[slot].copy_(self.ple.prev)
        self.history[slot].copy_(self.ple.conv.history)

    def clear(self, slot):
        if not 0 <= slot < self.prev.shape[0]:
            raise IndexError("lexical slot out of range")
        self.prev[slot].fill_(self.ple.eos)
        self.history[slot].zero_()

    def __call__(self, x, ids, slot_ids, lengths=None):
        batch, time = segmented.shape(x, slot_ids, lengths)
        if ids.ndim != 1 or ids.numel() != len(x) or ids.dtype != torch.long or ids.device != x.device:
            raise ValueError("ids must be CUDA int64 with one token per row")
        p, c = self.ple, self.ple.c
        rows = segmented.lexical_rows(ids, self.prev, slot_ids, lengths, batch, time,
                                       p.mult, p.sizes, p.offset, c.ngram_size,
                                       c.heads_per_ngram, p.eos)
        emb = p.data.index_select(0, rows.flatten()).view(torch.float8_e4m3fn)
        emb = (emb.float() * p.scale).to(x.dtype).view(len(ids), -1)
        key, val = F.linear(emb, p.kv).view(len(x), c.hc_count + 1, -1).split((c.hc_count, 1), 1)
        k = stream_norm(p.api, key, p.gain[0], c.rms_norm_eps)
        q = stream_norm(p.api, x, p.gain[1], c.rms_norm_eps)
        dot = (k * q).sum(-1, keepdim=True) / math.sqrt(c.hidden_size)
        gated = (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid() * val
        source = stream_norm(p.api, gated, p.gain[2], c.rms_norm_eps).flatten(1)
        conv = segmented.conv(source, self.history, p.conv.w, p.conv.step, slot_ids, lengths, batch, time)
        return segmented.mask_padded(x + (gated + conv.view_as(gated)), lengths, batch, time)
