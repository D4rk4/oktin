"""GPU regression on two real layers, including compressed attention and recurrent state."""
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from attention import Delta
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


def check_sparse(layer):
    """Match the original BF16 gather and both matrix products bit for bit."""
    a = layer.attn
    device = a.keys.device
    if (a.h, a.k, a.d) != (16, 2, 256):
        return
    for n in (8, 32, 128):
        rows = torch.randint(0, 24, (n, 2051), device=device)
        valid = torch.rand(rows.shape, device=device) > 0.3
        valid[:, 0] = True
        rows.masked_fill_(~valid, 0)
        q = torch.randn(n, a.h, a.d, device=device, dtype=a.keys.dtype)
        groups = q.view(n, a.k, a.h // a.k, a.d)

        def gather(cache):
            return cache.index_select(0, rows.flatten()).view(n, -1, a.k, a.d).transpose(1, 2)

        scores = (groups @ gather(a.keys).transpose(-1, -2)).float().mul_(a.d ** -0.5)
        probs = scores.masked_fill_(~valid[:, None, None], -torch.inf).softmax(-1)
        expected = (probs.to(q.dtype) @ gather(a.values)).reshape(n, -1)
        actual = a._sparse(q, rows, valid)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@torch.inference_mode()
def run():
    root = Path(os.environ["CK"])
    api = native(os.environ.get("OKTIN_NATIVE", "../../target/release/examples/libqwen4_native.so"))
    c = config(root, 128)
    c.indexer_budget = c.indexer_compress_ratio * 2
    pos = Positions(c)
    torch.manual_seed(101)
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
