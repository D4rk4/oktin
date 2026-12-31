"""GPU regression on two real layers, including compressed attention and recurrent state."""
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from attention import Attention, Conv, Delta
from weights import Weights, native, config
from model import Layer, Positions


def check_gdn(weights, prefix, c, api, x):
    """Compare two decode steps to raw checkpoint projections and a dense recurrence."""
    hk, hv = c.linear_num_key_heads, c.linear_num_value_heads
    dk, dv = c.linear_key_head_dim, c.linear_value_head_dim

    def weight(name):
        return weights.cuda(prefix + name)

    def project(name):
        return F.linear(x, weight(f"in_proj_{name}.weight"))

    raw = project("qkv")
    taps = weight("conv1d.weight").float()
    padded = F.pad(raw.T[None].float(), (taps.size(-1) - 1, 0))
    conv = F.conv1d(padded, taps, groups=raw.size(-1))
    qkv = F.silu(conv[0].T).to(x.dtype).float()
    q, k, v = qkv.split((hk * dk, hk * dk, hv * dv), dim=-1)

    def heads(t):
        t = t.reshape(len(x), hk, dk)
        unit = t / (t.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        return unit.repeat_interleave(hv // hk, dim=1)

    q, k = heads(q) / dk**0.5, heads(k)
    v = v.reshape(len(x), hv, dv)
    dt = F.softplus(project("a").float() + weight("dt_bias").float())
    decay = (-weight("A_log").float().exp() * dt).exp()
    beta = project("b").sigmoid().float()
    state = torch.zeros(hv, dv, dk, device=x.device, dtype=torch.float32)
    outputs = []
    for t in range(len(x)):
        state = state * decay[t, :, None, None]
        residual = v[t] - (state * k[t, :, None, :]).sum(-1)
        state += (beta[t, :, None] * residual).unsqueeze(-1) * k[t, :, None, :]
        outputs.append((state * q[t, :, None, :]).sum(-1))

    y = torch.stack(outputs).to(x.dtype)
    y = F.rms_norm(y.float(), (dv,), eps=c.rms_norm_eps).to(x.dtype)
    y = (y * weight("norm.weight")).flatten(1)
    z = project("z").float()
    proj = weight("out_proj.weight")
    # Chunk/step parity alone cannot detect a gate shared by both paths.
    for name, gate in (("sigmoid", z.sigmoid()), ("silu", z * z.sigmoid())):
        cfg = SimpleNamespace(**{**vars(c), "output_gate_type": name})
        layer = Delta(weights, prefix, cfg, api)
        actual = torch.cat([layer(token) for token in x.split(1)]).float()
        expected = F.linear((y * gate).to(x.dtype), proj).float()
        err = (actual - expected).norm(dim=-1) / expected.norm(dim=-1)
        state_err = (layer.state - state).norm() / state.norm()
        print("GDN", name, "per-token relative error", err.tolist(), "state", state_err.item())
        assert (err < .02).all() and state_err < .02


def check_conv(api):
    if not api.thor or not hasattr(api, "oktin_q4_conv4"):
        return
    taps = torch.randn(8192, 1, 4, device="cuda", dtype=torch.bfloat16)
    fast, slow = Conv(taps, api=api), Conv(taps)
    assert fast.conv4 is not None
    for n in (1, 33, 128, 513, 3968):
        x = torch.randn(n, 12352, device=taps.device, dtype=taps.dtype)[:, :8192]
        assert torch.equal(fast(x).view(torch.int16), slow(x).view(torch.int16))
        assert torch.equal(fast.history, slow.history)
    print("PASS four-tap GDN convolution and history")


def check_scores(api):
    if not api.thor or not hasattr(api, "oktin_q4_index"):
        return
    for n, m in ((33, 513), (128, 4096)):
        q = torch.randn(n, 4, 128, device="cuda", dtype=torch.bfloat16)
        keys = torch.randn(m, 128, device=q.device, dtype=q.dtype)
        scores = torch.full((n, m), torch.nan, device=q.device)
        rc = api.oktin_q4_index(q.data_ptr(), keys.data_ptr(), scores.data_ptr(),
                                n, m, torch.cuda.current_stream().cuda_stream)
        if rc == 801:
            print("SKIP QSA index on unsupported PTX")
            return
        assert rc == 0, rc
        ref = (q.float() @ keys.float().T).relu_().sum(1)
        torch.testing.assert_close(scores, ref, rtol=1e-4, atol=2e-5)
    # Four tokens complete one block. The masked final key first becomes
    # eligible on the fourth row. It must displace key zero, even amid ties.
    q = q[:33].fill_(1)
    keys = keys[:513].fill_(1)
    keys[0].zero_()
    scores = torch.full((len(q), len(keys)), torch.nan, device=q.device)
    rc = api.oktin_q4_index(q.data_ptr(), keys.data_ptr(), scores.data_ptr(),
                            len(q), len(keys), torch.cuda.current_stream().cuda_stream)
    assert rc == 0, rc
    complete = (2049 + torch.arange(len(q), device=q.device)) // 4
    scores.masked_fill_(torch.arange(len(keys), device=q.device) >= complete[:, None], -torch.inf)
    selected = scores.topk(512, sorted=False).indices.sort().values
    expected = torch.arange(512, device=q.device) + (complete > 512).long()[:, None]
    assert torch.equal(selected, expected)
    print("PASS FP32 index scores, partial tiles and causal top-512 membership")


def check_sparse(layer):
    """Keep decode exact and check the FP32 prefill path against a float reference."""
    a = layer.attn
    device = a.keys.device
    if (a.h, a.k, a.d) != (16, 2, 256):
        return
    for n in (8, 32, 128):
        rows = torch.randint(0, 24, (n, 2051), device=device)
        valid = torch.rand(rows.shape, device=device) > 0.3
        valid[:, 0] = True
        # First query has just one valid key. Last query covers every tail lane.
        valid[0, 1:] = False
        valid[1, :-1] = False
        valid[1, -1] = True
        valid[-1, :] = True
        rows.masked_fill_(~valid, 0)
        q = torch.randn(n, a.h, a.d, device=device, dtype=a.keys.dtype)

        def reference(q, rows, valid):
            groups = q.view(len(q), a.k, a.h // a.k, a.d)

            def gather(cache):
                return cache.index_select(0, rows.flatten()).view(len(q), -1, a.k, a.d).transpose(1, 2)

            scores = (groups @ gather(a.keys).transpose(-1, -2)).float().mul_(a.d ** -0.5)
            probs = scores.masked_fill_(~valid[:, None, None], -torch.inf).softmax(-1)
            return (probs.to(q.dtype) @ gather(a.values)).reshape(len(q), -1)

        if a.api.thor and n <= 8:
            expected = torch.cat([reference(*r) for r in zip(q.split(1), rows.split(1), valid.split(1))])
        else:
            expected = reference(q, rows, valid)
        actual = a._sparse(q, rows, valid)
        tail = a.values[rows[1, -1]].repeat_interleave(a.h // a.k, 0).flatten()
        assert torch.equal(actual[1], tail)
        if a.api.thor and n >= 32 and hasattr(a.api, "oktin_q4_qsa"):
            # FP32 dot products and normalization precede the BF16 probability store.
            groups = q.view(n, a.k, a.h // a.k, a.d).float()
            def selected(cache):
                return cache[rows].transpose(1, 2).float()
            score = (groups @ selected(a.keys).transpose(-1, -2)) * (a.d ** -0.5)
            p = score.masked_fill(~valid[:, None, None], -torch.inf).softmax(-1)
            ref = (p.bfloat16().float() @ selected(a.values)).reshape(n, -1)
            err = (actual.float() - ref).norm() / ref.norm()
            print("QSA prefill relative error", n, err.item())
            assert torch.isfinite(actual).all() and err < .004
        else:
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def check_indexed(weights, prefix, root, api):
    """Speculative rows must select exactly the same ordered keys as decode."""
    class Capture(Attention):
        def _index(self, *args):
            self.selection = super()._index(*args)
            return self.selection

        def _sparse(self, q, rows, valid):
            self.q = q
            self.y = super()._sparse(q, rows, valid)
            return self.y

    c = config(root, 4096)
    if c.indexer_budget >= c.context - 32:
        return
    a = Capture(weights, prefix, c, Positions(c), api)
    # A synthetic history followed by real attention projections. Old rejected
    # writes remain resident. Only the causally accessible prefix may be used.
    for data in (a.keys, a.values, a.raw, a.pool[:-1]):
        data.normal_()
    start = c.context - a.r - 16
    x = torch.randn(a.r + 16, c.hidden_size, dtype=a.inp.dtype, device=a.inp.device)
    pos = a.positions.ids[start:start + len(x)]

    for width in (4096, 32768, 131072, 163840, 196608, 229376, 262144):
        for tied in (False, True):
            scores = torch.randn(8, width // a.r, device=x.device)
            if tied:
                scores.round_()
            k = a.budget // a.r
            ref = torch.cat([s.topk(k, sorted=False).indices for s in scores.split(1)])
            for n in range(2, 9):
                actual = scores[:n].topk(k, sorted=False).indices
                assert torch.equal(actual, ref[:n]), ("topk order", width, n, tied)
    print("PASS ordered topk through 262144 positions with ties")

    def run(i, n, reject=False):
        p = pos[i:i+n]
        rows = x[i:i+n]
        out = a(-rows if reject else rows, p, a.positions.angles(p), c.context)
        return (*a.selection, a.q.view(torch.int16), a.y.view(torch.int16), out.view(torch.int16))

    ref = [torch.cat(parts) for parts in zip(*(run(i, 1) for i in range(len(x))))]
    pool = a.pool[:(start + len(x)) // a.r].clone()

    def compare(i, n):
        for name, actual, expect in zip(("topk", "valid", "q", "sparse", "output"), run(i, n), ref):
            target = expect[i:i+n]
            assert torch.equal(actual, target), (name, i, n, (actual != target).sum().item())
        end = (start + i + n) // a.r
        assert torch.equal(a.pool[:end], pool[:end]), ("pool", i, n)

    for offset in range(a.r):
        for width in range(1, 9):
            compare(offset, width)
            for kept in range(1, width):
                # Overwrite just the rejected suffix, then resume there.
                run(offset + kept, width - kept, reject=True)
                compare(offset + kept, 8)
    print("PASS indexed QSA offsets, widths, rejected suffixes and output")


@torch.inference_mode()
def run():
    root = Path(os.environ["CK"])
    api = native(os.environ.get("OKTIN_NATIVE", "../../target/release/examples/libqwen4_native.so"))
    c = config(root, 128)
    c.indexer_budget = c.indexer_compress_ratio * 2
    pos = Positions(c)
    torch.manual_seed(101)
    api.bulk = api.thor
    check_scores(api)
    check_conv(api)
    with Weights(root) as w:
        for kind in ("linear_attention", "full_attention"):
            i = next(i for i, t in enumerate(c.layer_types) if t == kind and i + 1 not in c.ple_layer_ids)
            layer = Layer(w, c, i, api, pos)
            x = torch.randn(24, c.hc_count, c.hidden_size, dtype=torch.bfloat16, device="cuda")
            if kind == "linear_attention":
                check_gdn(w, f"layers.{i}.linear_attn.", c, api, x[:2, 0].contiguous())

            def forward(a, b):
                p = pos.ids[a:b]
                return layer(x[a:b], p, p, pos.angles(p), b)
            ref = forward(0, len(x))
            layer.reset()
            if kind == "full_attention":
                if api.thor:
                    check_indexed(w, f"layers.{i}.self_attn.", root, api)
                check_sparse(layer)
                # Dropping the index is safe only when the entire request fits.
                p = pos.ids[:c.indexer_budget]
                dense = layer(x[:len(p)], p, p, pos.angles(p), len(p), indexed=False)
                assert (dense - ref[:len(p)]).float().norm() < .02 * ref[:len(p)].float().norm()
                layer.reset()
            step = torch.cat([forward(j, j+1) for j in range(len(x))])
            assert torch.isfinite(step).all()
            err = (step - ref).float().norm() / ref.float().norm()
            print(kind, "chunk/step relative error", err.item())
            assert err < .02


if __name__ == "__main__":
    run()
