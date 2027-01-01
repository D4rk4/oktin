"""Differential checks on a real 128K prefill using installed reference operators.

Use the Qwen4Exp build on the comparison host. Run with CK, OKTIN_NATIVE,
Q4_ENCODER_SHA256, OKTIN_PREFILL_CHUNK=4096, OKTIN_Q4_FUSED_TOPK=1 and
OKTIN_Q4_FUSED_QSA=1. See LONG_CONTEXT.md for the controls.
"""
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from attention import Positions, index_rotary, project, rotary
from bench_long import cases
from codec import Codec
from model import Layer, Lexical, select_experts
from weights import Weights, config, native

N, BLOCK = 131072, 4096


def different(a, b):
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("invalid comparison tensors")
    return int((a != b).sum())


def membership(a, b):
    left = a.int().sort(-1).values
    right = b.int().sort(-1).values
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("expected two selections with the same shape")
    at = torch.searchsorted(left, right).clamp_max_(left.size(1) - 1)
    lost = left.gather(-1, at) != right
    return {"rows": int(lost.any(-1).sum()), "replacements": int(lost.sum())}


def routed(logits):
    from vllm._custom_ops import topk_softmax

    probs = logits.new_empty((len(logits), 8), dtype=torch.float32)
    ids = torch.empty_like(probs, dtype=torch.int32)
    topk_softmax(probs, ids, torch.empty_like(ids), logits.contiguous(), True)
    return ids


def routers(mlp, inputs):
    both = F.linear(inputs, mlp.router)[:, :-1]
    split = F.linear(inputs, mlp.router[:-1])
    rounded = F.linear(inputs.double(), mlp.router[:-1].double()).float().bfloat16()
    expected = routed(rounded)
    actual = routed(both)
    v = both.float().topk(9).values
    stable = select_experts(split, 8, True, stable=True)[1]
    return {"tied_8_9": int((v[:, 7] == v[:, 8]).sum()),
            "stable_order_rows": int((stable != routed(split)).any(-1).sum()),
            "topk_same_logits": membership(select_experts(both, 8, True)[1], actual),
            "joined_vs_split": membership(actual, routed(split)),
            "joined_vs_ref": membership(actual, expected),
            "split_vs_ref": membership(routed(split), expected)}


def gdn_controls(layer, x, mixed, scale, state, history):
    """Vary the projection and chunk operator on a common incoming state."""
    from gate_math import cute_chunk
    from vllm.third_party.flash_linear_attention.ops.chunk import chunk_gated_delta_rule

    g = layer.attn
    prepare = g.fla[0]
    packed = g.fp8_in
    variants = {}
    try:
        for label, fn, weight in (("bf16_fla", chunk_gated_delta_rule, None),
                                  ("bf16_cute", cute_chunk, None),
                                  ("fp8_fla", chunk_gated_delta_rule, packed),
                                  ("fp8_cute", cute_chunk, packed)):
            g.state.copy_(state)
            g.conv.history.copy_(history)
            with patch.object(g, "fla", (prepare, fn)), patch.object(g, "fp8_in", weight):
                result = g(mixed)
            hidden = layer.b(layer.a.combine(x, result, scale))[0]
            routes = routed(F.linear(hidden, layer.mlp.router[:-1]))
            variants[label] = result.float(), g.state.clone(), routes
    finally:
        g.state.copy_(state)
        g.conv.history.copy_(history)

    def compare(ref, new):
        y, h, ids = variants[ref]
        z, end, other = variants[new]
        return {"output_rel_l2": float((z - y).norm() / y.norm()),
                "state_rel_l2": float((end - h).norm() / h.norm()),
                "experts": membership(ids, other)}

    return {"cute_only": compare("bf16_fla", "bf16_cute"),
            "qkvz_only": compare("bf16_fla", "fp8_fla"),
            "qkvz_on_cute": compare("bf16_cute", "fp8_cute"),
            "joint": compare("bf16_fla", "fp8_cute")}


def first_layer(layer, x, rate_log, bias):
    from vllm.models.qwen4_exp.nvidia.ops import hc
    from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import fused_post_conv_prep

    m, g = layer.a, layer.attn
    mixed, scale = m(x)
    streams = m.normalize(x).flatten(1)
    weight = m.down if m.padded is None else m.padded
    low, inj = m._project(streams, weight)[:, :len(m.down)].split([m.up.size(1), m.n], -1)
    gate = m._project(hc.hc_silu(low, m.n), m.up)
    ref_mix = hc.hc_gate_mix(streams, gate, m.n)
    state, history = g.state.clone(), g.conv.history.clone()
    out = g(mixed)
    mid = m.combine(x, out, scale)
    ref_mid = hc.hc_combine(x.flatten(1), out, inj, m.n).view_as(x)
    report = routers(layer.mlp, layer.b(mid)[0])
    report["hc_mix_elements"] = different(mixed, ref_mix)
    report["hc_combine_elements"] = different(mid, ref_mid)
    g.conv.history.copy_(history)
    raw, z, a, b = g._inputs(mixed)
    qkv = g.conv(raw).contiguous()
    *_, beta = fused_post_conv_prep(qkv, a.contiguous(), b.contiguous(), rate_log, bias, g.hk, g.dk, g.dv)
    report["beta_mae"] = [float((t - beta).abs().mean()) for t in (b.sigmoid().float(), b.float().sigmoid())]
    from vllm.third_party.flash_linear_attention.ops.fused_norm_gate import rms_norm_gated
    y = qkv[:, -g.hv*g.dv:].contiguous().view(-1, g.hv, g.dv)
    # This FLA build returns its result in the input tensor. Give it a private copy.
    gold = rms_norm_gated(y.clone(), z.view_as(y), g.gain, None, activation="sigmoid", eps=g.eps)
    report["gdn_gate_elements"] = different(g._gated(y, z), gold.flatten(1))
    if m.fp32_gates:
        expected = hc.grouped_gemma_rmsnorm(x.flatten(1), m.gain.flatten(), m.eps, m.n)
        report["hc_norm_elements"] = different(streams, expected)
    if g.fp8_in is not None and g.fla is not None and os.getenv("OKTIN_Q4_CUTE_GDN") == "1":
        report["gdn_controls"] = gdn_controls(layer, x, mixed, scale, state, history)
    g.state.copy_(state)
    g.conv.history.copy_(history)
    return report


class HostRows:
    """Gather just the rows used by the lexical layer. Keep the table off GPU."""
    def __init__(self, chunks):
        self.chunks = chunks

    def index_select(self, dim, ids):
        if dim != 0:
            raise ValueError("expected row indices")
        unique, inv = torch.unique(ids.cpu(), sorted=True, return_inverse=True)
        parts = []
        start = 0
        for data in self.chunks:
            idx = unique[(unique >= start) & (unique < start + len(data))]
            if len(idx):
                parts.append(data.view(torch.uint8).index_select(0, idx - start))
            start += len(data)
        return torch.cat(parts).index_select(0, inv).cuda()


def host_lexical(lex, weights, prefix):
    lex.data = HostRows([weights.get(prefix + f"shard_{i}.weight") for i in range(lex.c.split_ngram_parts)])


def table(context):
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbeddingBase

    class TextRoPE:
        rotary_dim, base, max_position_embeddings = 64, 1e7, context
        _compute_inv_freq = RotaryEmbeddingBase._compute_inv_freq

    with torch.device("cuda"):
        return RotaryEmbeddingBase._compute_cos_sin_cache(TextRoPE()).bfloat16()


def reference_prepare(a, weights, ps, cs, proj, cache, comp):
    from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import qsa_prepare

    def seq(n):
        return torch.arange(n, dtype=torch.int32, device=ps.device)

    q = comp.new_empty((len(ps), 4, 128))
    _, _, _, iq, ik = proj.split(a.parts, -1)
    groups = seq(len(ps) // 4)
    state = proj.new_zeros((1, 64, 128))
    # Every block starts and ends at a compression boundary. No carry-in.
    main_q, gate = qsa_prepare(
        iq, ik, ps, cs, weights[2], weights[3], a.c.rms_norm_eps, q, state,
        ps % 64, seq(1)[None], seq(2) * len(ps), ps.int(), comp, ps // 4,
        torch.stack((torch.zeros_like(groups), groups), dim=-1),
        compress_ratio=4, mrope_section=(11, 11, 10), rope_pos_offset=None,
        main_qkv=proj[:, :9216], main_q_norm_weight=weights[0], main_k_norm_weight=weights[1],
        main_eps=a.c.rms_norm_eps, main_kv_cache=cache, main_slot_mapping=ps,
        main_k_scale=1., main_v_scale=1.)
    return q, main_q, gate

def timed(fn):
    for _ in range(3):
        fn()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(11)]
    events[0].record()
    for event in events[1:]:
        value = fn()
        event.record()
    events[-1].synchronize()
    return value, round(events[0].elapsed_time(events[-1]) / 10, 4)


def compare_sparse(a, ps, cache, chosen, mq, gate):
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import expand_qsa_block_indices

    packed = chosen.new_empty((len(ps), 2052))
    expand_qsa_block_indices(chosen, ps.int(), ((ps + 1) // 4).int(), 4, 2048, packed)
    valid = ps.new_tensor(range(2051))[None] < packed[:, -1:]
    rows = packed[:, :-1].long().contiguous().masked_fill_(~valid, 0)
    if (rows < 0).any() or (rows > ps[:, None]).any():
        raise ValueError("noncausal indices")
    pages = torch.arange(len(cache), device=ps.device, dtype=torch.int32)[None]
    req = torch.zeros_like(ps, dtype=torch.int32)
    k, v = cache.chunk(2, -1)

    def sparse(keys, values):
        return qsa_sparse_paged_attention(mq, keys, values, packed, pages, req, True,
                                          k_scale=1., v_scale=1., output_gate=gate)
    a.keys[:N] = k.view(N, 2, 256)
    a.values[:N] = v.view(N, 2, 256)
    out, native_ms = timed(lambda: a._sparse(mq, rows, valid).view_as(mq))
    ref, bf16_ms = timed(lambda: sparse(k, v))
    fp8 = [x.clamp(-448, 448).to(torch.float8_e4m3fn) for x in (k, v)]
    _, fp8_ms = timed(lambda: sparse(*fp8))
    result = {"oktin_ms": native_ms, "reference_bf16_ms": bf16_ms, "reference_fp8_ms": fp8_ms,
              "bf16_gate_diff": different(out * gate.sigmoid(), ref),
              "fp32_gate_diff": different((out.float() * gate.float().sigmoid()).bfloat16(), ref)}
    if a.api.fast_qsa:
        from fast_qsa import prefill
        compact = chosen.long().contiguous()
        fast, result["online_ms"] = timed(lambda: prefill(mq.contiguous(), gate, a.keys, a.values, compact, ps))
        delta = fast.view_as(mq).float() - ref.float()
        result["online_error"] = float(delta.norm() / ref.float().norm())
    return result


def ideal_groups(q, k, ps, kp):
    # Compare only the rotation and dot, starting from the same BF16-normalized rows.
    freq = 1e7 ** (-torch.arange(0, 64, 2, device=ps.device, dtype=torch.double) / 64)

    def rotate(t, ids):
        phase = freq * ids.double()[:, None, None]
        return rotary(t.double(), (phase.cos(), phase.sin()))

    scores = (rotate(q, ps) @ rotate(k, kp)[:, 0].T).relu_().sum(1)
    scores.masked_fill_(kp[None, :] // 4 >= (ps[:, None] + 1) // 4, -torch.inf)
    return scores.topk(512, sorted=False).indices


def partial_products(x, angles, y):
    """Distinguish a fused multiply-add from rounding neither or both products."""
    co, si = [t.float() for t in angles]
    r, i = x[..., :32].float(), x[..., 32:64].float()
    result = []
    for lhs, rhs, target in ((r * co, -i * si, y[..., :32]), (i * co, r * si, y[..., 32:64])):
        result.append([different((a + b).bfloat16(), target) for a, b in (
            (lhs, rhs), (lhs.bfloat16(), rhs), (lhs, rhs.bfloat16()), (lhs.bfloat16(), rhs.bfloat16()))])
    return result


def cutoff_probe(a, q, actual, reference):
    """Re-score only differing IDs. Equal FP32 scores can hide a nonzero exact gap."""
    rows = (actual.sort(-1).values != reference.sort(-1).values).any(-1).nonzero().flatten()
    result = []
    scores = a._scores(q, N // 4)
    for i in rows[:8].tolist():
        left, right = set(actual[i].tolist()), set(reference[i].tolist())
        ids = sorted(left ^ right)
        if not ids:
            continue
        exact = (q[i].double() @ a.pool[ids].double().T).relu().sum(0)
        result.append(dict(row=i, ids=ids, oktin=sorted(left-right), reference=sorted(right-left),
                           fp32=scores[i, ids].tolist(), fp64=exact.tolist()))
    return result


def compare_index(a, ps, proj, cache, comp, ref, modes):
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_select_paged_prefill

    q, mq, gate = ref
    qg, _, _, iq, _ = proj.split(a.parts, -1)
    qn = a._head_norm(qg.view(BLOCK, 16, 512).chunk(2, -1)[0], a.gains[0])
    iqn = a._head_norm(iq.view(BLOCK, 4, 128), a.gains[2])
    raw = a.raw[:N].view(-1, 4, 128).float().mean(1).bfloat16()
    ikn = a._head_norm(raw[:, None], a.gains[3])
    kp = a.positions.ids[:N:4]
    complete = (ps + 1) // 4
    starts = torch.tensor([0, BLOCK], device=ps.device, dtype=torch.int32)
    pages = torch.arange(len(comp), device=ps.device, dtype=torch.int32)[None]
    chosen = q.new_empty((BLOCK, 512), dtype=torch.int32)
    visible = complete.int()
    _, ms = timed(lambda: qsa_select_paged_prefill(q, comp, pages, starts, visible, 2048, 4, BLOCK, chosen, N))
    a.pool = comp.float().view(-1, 128)
    actual, own_ms = timed(lambda: a._select(q, complete, N // 4))
    report = {"same_inputs": membership(actual, chosen), "reference_ms": ms, "oktin_ms": own_ms}
    if a.api.qk_prep:
        xq = qg.view(BLOCK, 16, 512).chunk(2, -1)[0]
        prepared = a._rotate(xq, a.gains[0], modes["wide"].angles(ps))
        report["prepared_q_elements"] = different(prepared, mq)
    if report["same_inputs"]["rows"]:
        report["cutoff"] = cutoff_probe(a, q, actual, chosen)
    if a.api.fast_index:
        from fast_qsa import select
        with patch.object(a.api, "fast_index", False):
            fallback, report["fallback_ms"] = timed(lambda: a._select(q, complete, N // 4))
        native = select(q, a.pool, complete) if a.api.paired_index else actual
        paired = actual if a.api.paired_index else select(q, a.pool, complete, paired=True)
        report["paired_vs_reference"] = membership(paired, chosen)
        report["changed_slots"] = different(native, fallback)
        if report["changed_slots"]:
            raise AssertionError("fast selection changed group IDs or their order")
    report["query_rounding"] = partial_products(iqn, modes["wide"].angles(ps), q)
    report["key_rounding"] = partial_products(ikn, modes["wide"].angles(kp), comp.view(-1, 1, 128))
    step = slice(None, None, 16)
    ideal = ideal_groups(iqn[step], ikn, ps[step], kp)
    report["reference_vs_double"] = membership(chosen[step], ideal)
    for name, pos in modes.items():
        ang = pos.angles(ps)
        qi = rotary(iqn, ang)
        ki = rotary(ikn, pos.angles(kp))[:, 0]
        a.pool = ki.float()
        selected = a._select(qi, complete, N // 4)
        report[name] = {"q_diff": different(rotary(qn, ang), mq), "iq_diff": different(qi, q),
                        "ik_diff": different(ki, comp.view(-1, 128)), "vs_reference": membership(selected, chosen),
                        "vs_double": membership(selected[step], ideal)}
    thor = modes["wide"]
    matched_q = index_rotary(iqn, thor.angles(ps), key=False)
    matched_k = index_rotary(ikn, thor.angles(kp), key=True)[:, 0]
    a.pool = matched_k.float()
    picked = a._select(matched_q, complete, N // 4)
    a.positions = thor
    a.pool = F.pad(a.pool, (0, 0, 0, 1))
    rows, _ = a._index(iq, proj[:, -128:], ps, thor.angles(ps), N)
    if not torch.equal(rows[:, :2048:4] // 4, picked):
        raise AssertionError("streaming index disagrees with the batched calculation")
    report["thor"] = {"iq_diff": different(matched_q, q), "ik_diff": different(matched_k, comp.view(-1, 128)),
                      "vs_reference": membership(picked, chosen), "vs_double": membership(picked[step], ideal)}
    report["sparse"] = compare_sparse(a, ps, cache, chosen, mq, gate)
    return report


@torch.inference_mode()
def run():
    root = Path(os.environ["CK"])
    api = native(os.environ["OKTIN_NATIVE"])
    c = config(root, 134144)
    codec = Codec(root, os.environ["Q4_ENCODER_SHA256"], c.vocab_size)
    text = next(s for name, s, _, _ in cases() if name == "deps")
    ids = codec.chat([{"role": "user", "content": text}], enable_thinking=False)
    if len(ids) != 131167 or c.hc_count != 4 or c.ple_layer_ids != [2] or c.layer_types[3] != "full_attention":
        raise ValueError("requires the 35B-A3B checkpoint and fixed deps input")
    modes = {}
    for i, key in enumerate(("default", "wide")):
        with patch.dict(os.environ, OKTIN_Q4_THOR_ROPE=str(i)):
            modes[key] = Positions(c)
    p = modes["default"]
    tokens = p.ids.new_tensor(ids[:N])
    cs = table(c.context)
    report = {name: different(torch.cat(pos.angles(p.ids[:N]), -1)[:, 0], cs[:N])
              for name, pos in modes.items()}
    with Weights(root) as w, patch.object(Lexical, "_load", host_lexical):
        layers = [Layer(w, c, i, api, p) for i in range(4)]
        names = ("q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm")
        weights = [w.cuda("layers.3.self_attn." + t + ".weight") for t in names]
        emb = w.cuda("embed_tokens.weight")
        a = layers[-1].attn
        cache = emb.new_zeros((N // 64, 64, 2, 512))
        comp = emb.new_zeros((N // 256, 64, 128))
        for start in range(0, N, BLOCK):
            ps = p.ids[start:start + BLOCK]
            seq = tokens[start:start + BLOCK]
            x = emb.index_select(0, seq)[:, None].expand(-1, c.hc_count, -1)
            if start == N - BLOCK:
                report["layer0"] = first_layer(layers[0], x.contiguous(), w.cuda("layers.0.linear_attn.A_log"),
                                               w.cuda("layers.0.linear_attn.dt_bias"))
            for layer in layers[:3]:
                x = layer(x, seq, ps, p.angles(ps), start + BLOCK)
            mixed = layers[-1].a(x)[0]
            proj = project(api, mixed, a.inp, a.tiles)
            ref = reference_prepare(a, weights, ps, cs, proj, cache, comp)
            a.raw[ps] = proj[:, -128:]
        del layers, layer, emb
        torch.cuda.empty_cache()
        report["layer3"] = compare_index(a, ps, proj, cache, comp, ref, modes)
    return report


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        print(json.dumps(run(), indent=2))
