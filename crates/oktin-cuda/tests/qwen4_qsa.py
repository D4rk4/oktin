r"""Check fused Qwen4 prefill against the existing kernels on Jetson Thor.

nvcc -O3 -std=c++17 --use_fast_math -arch=sm_110a -Xcompiler -fPIC --shared \
    kernels/qwen4_qsa.cu kernels/qwen4_index.cu -o libqwen4_qsa.so
python3 tests/qwen4_qsa.py --lib ./libqwen4_qsa.so [--bench] [--large]
python3 tests/qwen4_qsa.py --worker --lib ../../target/release/examples/libqwen4_native.so
"""
import argparse
import ctypes as C
import statistics

import torch


def bind(lib, name, pointers):
    fn = getattr(lib, "oktin_qwen4_" + name)
    fn.argtypes = [C.c_void_p] * pointers + [C.c_int, C.c_int, C.c_void_p]
    fn.restype = C.c_int
    return fn


def launch(fn, *args):
    rc = fn(*args, torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"{fn.__name__} returned CUDA error {rc}")


def timed(control, fused):
    samples = [[], []]
    for rep in range(11):
        for j in (rep % 2, 1 - rep % 2):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            (control, fused)[j]()
            b.record()
            b.synchronize()
            if rep >= 2:
                samples[j].append(a.elapsed_time(b))
    before, after = map(statistics.median, samples)
    print(f"  CUDA medians {before:.3f} -> {after:.3f} ms ({before / after:.2f}x)")


def check_qsa(lib, n, context, bench, shared=None):
    original = bind(lib, "qsa", 8)
    merged = bind(lib, "qsa_fused", 6)
    q = torch.randn(n, 16, 256, device="cuda", dtype=torch.bfloat16)
    keys = q.new_empty((context, 2, 256)).normal_()
    values = torch.randn_like(keys)
    rows = torch.randint(context, (n, 2051), device=q.device)
    valid = torch.rand(rows.shape, device=q.device) > (0 if bench else 0.15)
    if shared is not None:
        # A shared core and a disjoint per-query sample. All full groups
        # contain four consecutive tokens. Place the cutoff group last.
        available = (context - n) // 4
        pool = torch.randperm(available, device=q.device)
        groups = pool[:shared].expand(n, -1)
        offsets = torch.arange(512 - shared, device=q.device)
        base = torch.randint(available - shared, (n, 1), device=q.device)
        varying = pool[shared + (base + offsets) % (available - shared)]
        chosen = torch.cat((groups, varying), dim=1).sort().values.roll(1, dims=1)
        rows[:, :2048] = (chosen[:, :, None] * 4 + torch.arange(4, device=q.device)).flatten(1)
        end = context - n + torch.arange(n, device=q.device)[:, None] + 1
        rows[:, 2048:] = end // 4 * 4 + torch.arange(3, device=q.device)
        valid[:, :2048] = True
        valid[:, 2048:] = rows[:, 2048:] < end
    valid[0] = False
    valid[1:4, :] = False
    for i in range(1, 4):
        valid[i, -i] = True
    rows[4, :] = torch.arange(2051, device=q.device) % min(context, 3)
    rows[5, :2] = torch.tensor([-1, context], device=q.device)
    valid[4:6] = True
    valid[-1] = True
    q[6].zero_()
    q[7] *= 50
    scores = q.new_empty((n, 16, 2051), dtype=torch.float32)
    prob = q.new_empty(scores.shape)
    expected, output = torch.empty_like(q), torch.full_like(q, torch.nan)
    inputs = [t.data_ptr() for t in (q, keys, values, rows, valid)]

    def control():
        launch(original, *inputs, scores.data_ptr(), prob.data_ptr(), expected.data_ptr(), n, context)

    def fused():
        launch(merged, *inputs, output.data_ptr(), n, context)

    control()
    fused()
    assert torch.equal(output.view(torch.int16), expected.view(torch.int16)), (
        n, context, (expected.float() - output.float()).abs().max().item())
    assert torch.isfinite(output).all() and not torch.count_nonzero(output[0])
    for i in range(1, 4):
        assert torch.equal(output[i], values[rows[i, -i]].repeat_interleave(8, 0))
    print(f"PASS QSA bitwise n={n} context={context} shared_groups={shared}")
    if bench:
        timed(control, fused)


def check_index(lib, n, m, bench):
    original = bind(lib, "index", 3)
    merged = bind(lib, "index_topk", 5)
    q = torch.randn(n, 4, 128, device="cuda", dtype=torch.bfloat16)
    keys = q.new_empty((m, 128)).normal_()
    complete = (torch.arange(n, device=q.device) + m * 4 - n + 1).clamp_min_(0) // 4
    # Include empty, partially filled, full and cross-segment cutoff ties.
    complete[:8] = torch.tensor([0, 7, 511, 512, 513, 4096, 4097, m], device=q.device).clamp_max_(m)
    q[7].zero_()
    q[8].fill_(1)
    q[9].fill_(-1)
    if not bench:
        keys[1::3].copy_(keys[0].expand_as(keys[1::3]))
        keys[2::3].zero_()
        keys[-1].fill_(10)
        complete[8] = m
    scores = q.new_empty((n, m), dtype=torch.float32)
    groups = torch.arange(m, device=q.device)
    parts = (m + 4095) // 4096
    scratch = complete.new_empty((n, parts, 512)) if parts > 1 else None
    output = complete.new_full((n, 512), -1)

    def control():
        launch(original, q.data_ptr(), keys.data_ptr(), scores.data_ptr(), n, m)
        scores.masked_fill_(groups >= complete[:, None], -torch.inf)
        return scores.topk(512, sorted=False).indices

    def fused():
        launch(merged, q.data_ptr(), keys.data_ptr(), complete.data_ptr(),
               scratch.data_ptr() if scratch is not None else None, output.data_ptr(), n, m)

    expected = control()
    fused()
    if not torch.equal(output, expected):
        bad = torch.nonzero(output != expected)[0]
        i, j = bad.tolist()
        raise AssertionError((n, m, i, j, output[i, j].item(), expected[i, j].item(),
                              "mismatched IDs", (output != expected).sum().item()))
    print(f"PASS top-512 ordered IDs n={n} groups={m}")
    if bench:
        timed(control, fused)


def check_worker(library):
    """Exercise the Rust bridge and actual worker dispatch without a checkpoint."""
    import os
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workers" / "qwen4"))
    from attention import Attention
    from weights import native

    with patch.dict(os.environ, OKTIN_PREFILL_CHUNK="4096", OKTIN_Q4_FUSED_QSA="1",
                    OKTIN_Q4_FUSED_TOPK="1"):
        api = native(library)
    assert api.fused_qsa is not None and api.fused_topk is not None

    a = Attention.__new__(Attention)
    a.api = api
    a.h, a.k, a.d = 16, 2, 256
    a.r, a.budget, a.i, a.j = 4, 2048, 4, 128
    n, count = 2048, 4097
    a.positions = SimpleNamespace(ids=torch.arange(count * 4, device="cuda"))
    a.pool = torch.randn(count, 128, device="cuda", dtype=torch.bfloat16).float()
    iq = torch.randn(n, 4, 128, device="cuda", dtype=torch.bfloat16)
    complete = (a.positions.ids[-n:] + 1) // 4
    q = iq.new_empty((33, 16, 256)).normal_()
    a.keys = q.new_empty((count * 4, 2, 256)).normal_()
    a.values = torch.randn_like(a.keys)

    def checked(fn):
        def call(*args):
            rc = fn(*args)
            assert rc == 0, rc
            return rc
        return Mock(side_effect=call)

    index, qsa = checked(api.fused_topk), checked(api.fused_qsa)
    api.fused_qsa = api.fused_topk = None
    expected = a._select(iq, complete, count)
    rows = (4 * expected[:len(q), :, None] + a.positions.ids[:4]).flatten(1)
    tail = complete[:len(q), None] * 4 + a.positions.ids[:3]
    rows = torch.cat((rows, tail), dim=1)
    valid = rows <= a.positions.ids[-n:][:len(q), None]
    reference = a._sparse(q, rows, valid)
    api.fused_topk, api.fused_qsa = index, qsa
    a._select(iq[:-1], complete[:-1], count)
    index.assert_not_called()
    assert torch.equal(a._select(iq, complete, count), expected)
    assert torch.equal(a._sparse(q, rows, valid).view(torch.int16), reference.view(torch.int16))
    index.assert_called_once()
    qsa.assert_called_once()
    # cudaErrorNotSupported must take the old paths on both calls.
    api.fused_topk = api.fused_qsa = Mock(return_value=801)
    assert torch.equal(a._select(iq, complete, count), expected)
    assert torch.equal(a._sparse(q, rows, valid).view(torch.int16), reference.view(torch.int16))
    print("PASS worker dispatch, ordered IDs, bitwise attention and unsupported fallback")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", default="./libqwen4_qsa.so")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--worker", action="store_true", help="test Rust bridge and worker instead")
    parser.add_argument("--only", choices=("qsa", "index"))
    parser.add_argument("--shared-groups", type=int, default=384,
                        help="shared core size in the additional grouped fixture (0..512)")
    args = parser.parse_args()
    if not 0 <= args.shared_groups <= 512:
        parser.error("--shared-groups must be in 0..512")
    torch.manual_seed(2205)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        if args.worker:
            check_worker(args.lib)
            return
        lib = C.CDLL(args.lib)
        if args.only != "index":
            check_qsa(lib, 32, 7, False)
            check_qsa(lib, 33, 2051, False)
            check_qsa(lib, 128, 131072, args.bench)
            check_qsa(lib, 128, 131072, args.bench, args.shared_groups)
            if args.large:
                check_qsa(lib, 4096, 131072, args.bench)
                check_qsa(lib, 4096, 131072, args.bench, args.shared_groups)
        if args.only != "qsa":
            for m in (512, 513, 2047, 4095, 4096, 4097, 4351, 8192, 32769, 65536):
                check_index(lib, 33, m, False)
            check_index(lib, 128, 32768, args.bench)
            if args.large:
                check_index(lib, 4096, 32768, args.bench)


if __name__ == "__main__":
    main()
