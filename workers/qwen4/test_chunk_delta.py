"""Verify the opt-in WY prefill against native GDN on the current stream.

The small reference computes an independent CPU recurrence and compares CUDA outputs.
On Thor set OKTIN_NATIVE and optionally CK, then run python3 test_chunk_delta.py
with --bench for CUDA event timings and --checkpoint for real projections.
"""
import argparse
import os
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch


def fixture(n, device):
    qkv = torch.randn(n, 8192, dtype=torch.bfloat16, device=device)
    decay = torch.exp(-.2 * torch.rand(n, 32, device=device))
    beta = torch.rand_like(decay)
    state = torch.randn(32, 128, 128, device=device) * .1
    qkv[1, :4096] *= 1e-4
    qkv[2, :2048] = 0
    decay[31:33, 0] = 0
    beta[:, 1] = 0
    decay[:, 2] = 1
    # Collinear keys without decay expose cancellation in a power-series solve.
    qkv[1:, 2176:2304] = qkv[0, 2176:2304]
    return qkv, decay, beta, state


def cpu_reference():
    x, decay, beta, state = fixture(35, "cpu")
    from chunk_delta import chunk_gdn
    out = x.new_empty(35, 32, 128, device="cuda")
    actual = state.cuda()
    chunk_gdn(x.cuda(), decay.cuda(), beta.cuda(), actual, out)
    out, actual = out.cpu(), actual.cpu()
    q, k, v = x.float().split([2048, 2048, 4096], 1)

    def unit(t):
        t = t.view(len(x), 16, 128)
        return (t / (t.square().sum(-1, keepdim=True) + 1e-6).sqrt()).repeat_interleave(2, 1)

    q, k = unit(q) / 128**.5, unit(k)
    for i, value in enumerate(v.view(len(x), 32, 128)):
        state *= decay[i, :, None, None]
        update = beta[i, :, None] * (value - (state * k[i, :, None]).sum(-1))
        state += update[:, :, None] * k[i, :, None]
        torch.testing.assert_close(out[i].float(), (state * q[i, :, None]).sum(-1),
                                   rtol=.004, atol=1e-6)
    torch.testing.assert_close(actual, state, rtol=3e-5, atol=2e-6)
    print("PASS grouped keys, reset, no writes, tiny Q/K and incomplete chunk")


def check_chunks(api, n, bench):
    from chunk_delta import chunk_gdn
    x, decay, beta, initial = fixture(n, "cuda")
    state = initial.clone()
    out = x.new_empty(n, 32, 128)
    stream = torch.cuda.current_stream().cuda_stream

    def native(start, count):
        rc = api.oktin_q4_gdn(x[start].data_ptr(), decay[start].data_ptr(), beta[start].data_ptr(),
                              state.data_ptr(), out[start].data_ptr(), count, 16, 32, 128, 128, stream)
        if rc:
            raise RuntimeError(f"CUDA GDN launch failed ({rc})")

    checkpoints = state.new_empty((n + 31) // 32, *state.shape)
    for i, boundary in enumerate(checkpoints):
        native(i * 32, min(32, n - i * 32))
        boundary.copy_(state)
    expected = out.clone()
    state.copy_(initial)
    trace = torch.empty_like(checkpoints)
    chunk_gdn(x, decay, beta, state, out, trace)
    rel = (trace - checkpoints).flatten(1).norm(dim=1) / checkpoints.flatten(1).norm(dim=1)
    err = (out.float() - expected).norm() / expected.float().norm()
    print(f"T={n} relative errors, output={err.item():.6g} worst_boundary={rel.max().item():.6g}")
    assert err < .0003 and rel.max() < .00002
    assert torch.equal(state, trace[-1])

    def chunked():
        chunk_gdn(x, decay, beta, state, out)

    state.copy_(initial)
    recorded = out.clone()
    chunked()
    assert torch.equal(out, recorded) and torch.equal(state, trace[-1])
    if bench:
        def time(fn):
            events = [torch.cuda.Event(enable_timing=True) for _ in range(12)]
            state.copy_(initial)
            for event in events:
                event.record()
                fn()
            torch.cuda.synchronize()
            return statistics.median(a.elapsed_time(b) for a, b in zip(events, events[1:]))

        print(f"T={n} native_ms={time(lambda: native(0, n)):.4f} wy_ms={time(chunked):.4f}")


def check_layer(api):
    from chunk_delta import chunk_gdn
    from attention import Delta
    from model import Mixer
    from speculative import _Replay, _Rewind
    from weights import Weights, config

    root = Path(os.environ["CK"])
    cfg = config(root, 8192)
    with Weights(root) as weights:
        mixer = Mixer(weights, "layers.0.attn_hyper_connection.", cfg, api)
        layer = Delta(weights, "layers.0.linear_attn.", cfg, api)
        rows = weights.get("embed_tokens.weight")[:4096].cuda()
    x, _ = mixer(rows[:, None].expand(-1, cfg.hc_count, -1))
    run = layer.chunk_gdn
    assert run is chunk_gdn
    layer.chunk_gdn = None
    reference = layer(x)
    final = layer.state.clone()
    layer.reset()
    layer.chunk_gdn = run
    before = layer.state.data_ptr()
    value = layer(x)
    assert layer.state.data_ptr() == before
    err = (value.float() - reference).norm() / reference.float().norm()
    rel = (layer.state - final).norm() / final.norm()
    print(f"layer 0 projection relative errors, output={err.item():.6g} state={rel.item():.6g}")
    assert err < .01 and rel < .00002

    # Reject five of eight speculative inputs. Resume with one different token.
    saved = layer.state.clone()
    history = layer.conv.history.clone()
    rewind = []
    layer(x[:8], rewind=rewind)
    layer.state.copy_(saved)
    for restore in rewind:
        restore(3)
    actual = layer(x[8:9])
    after = layer.state.clone()
    layer.state.copy_(saved)
    layer.conv.history.copy_(history)
    for row in x[:3].split(1):
        layer(row)
    assert torch.equal(actual, layer(x[8:9]))
    assert torch.equal(after, layer.state)
    if hasattr(api, "oktin_q4_gdn_replay"):
        # Compact replay stores only the anchor until the next verification.
        layer.state.copy_(saved)
        layer.conv.history.copy_(history)
        model = SimpleNamespace(c=cfg, positions=SimpleNamespace(ids=x),
                                delta_states=lambda: [layer.state])
        replay = _Replay(model)
        rewind = _Rewind(replay)
        layer(x[:8], rewind=rewind)
        replay.accept(3)
        for restore in rewind:
            restore(3)
        assert torch.equal(actual, layer(x[8:9], rewind=_Rewind(replay)))
        assert torch.equal(after, layer.state)
    print("PASS first token and state after rejected suffix")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--checkpoint", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    cpu_reference()
    from weights import native

    os.environ.update(OKTIN_Q4_CHUNK_GDN="1", OKTIN_PREFILL_CHUNK="4096")
    api = native(os.environ["OKTIN_NATIVE"])
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (512, 513, 3968, 4096):
            check_chunks(api, n, args.bench and n == 4096)
        if args.checkpoint:
            check_layer(api)


if __name__ == "__main__":
    main()
