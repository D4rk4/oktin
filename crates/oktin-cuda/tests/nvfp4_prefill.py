"""Compare row-major prefill and decode. The normal build tests exact fallback.

Build nvfp4_moe.cu with -DOKTIN_NVFP4_PREFILL_MMA to exercise the larger scratch.
python3 tests/nvfp4_prefill.py --lib ./libnew.so [--reference ./libold.so] [checkpoint]
"""
import argparse
import ctypes
import statistics
import struct
from pathlib import Path

import torch

from nvfp4_moe import load_experts


def signature(op):
    p, i = ctypes.c_void_p, ctypes.c_int
    op.argtypes = [p, i, p, p, p, p, p, i, i, i, i, p]
    op.restype = i
    return op


def check(args):
    torch.manual_seed(74113)
    lib = ctypes.CDLL(str(args.lib.resolve()))
    baseline = ctypes.CDLL(str(args.reference.resolve())) if args.reference else lib
    ref = signature(baseline.oktin_nvfp4_moe_decode)
    decode = signature(lib.oktin_nvfp4_moe_decode)
    candidate = signature(lib.oktin_nvfp4_moe_prefill)
    direct = signature(lib.oktin_nvfp4_moe_prefill_bf16)
    lib.oktin_nvfp4_has_prefill.argtypes = []
    lib.oktin_nvfp4_has_prefill.restype = ctypes.c_int
    enabled = lib.oktin_nvfp4_has_prefill()
    assert enabled in (0, 1)
    print("MMA prefill enabled", bool(enabled), flush=True)
    experts = load_experts(args.checkpoint, 2048, 512, 256)
    table = b"".join(struct.pack("=QQf4x", w.data_ptr(), s.data_ptr(), g)
                     for expert in experts for w, s, g in expert)
    desc = torch.tensor(list(table), dtype=torch.uint8, device="cuda")
    x = torch.randn(4097, 2048, device="cuda").bfloat16().float()
    bf16 = x.bfloat16()
    ids = torch.randint(256, (4097, 8), device="cuda", dtype=torch.int32)
    weights = torch.randn(ids.shape, device="cuda").softmax(-1)
    # Force an overfull expert, masked routes, duplicate picks, and a masked token.
    ids[:32] = 0
    ids[32, 4:] = 256
    ids[33] = -1
    weights[(ids < 0) | (ids >= 256)] = torch.nan
    extra = 2048 if enabled else 0
    scratch = x.new_empty(len(x) * 8 * (512 + extra) + 32)
    mid = scratch[:len(x) * 8 * 512].view(len(x), 8, 512)
    out = torch.empty_like(x)
    stream = torch.cuda.current_stream().cuda_stream

    def launch(op, n, data):
        return op(desc.data_ptr(), len(experts), data.data_ptr(), ids.data_ptr(), weights.data_ptr(),
                  mid.data_ptr(), out.data_ptr(), n, 8, 2048, 512, stream)

    def run(op, n):
        status = launch(op, n, bf16 if op is direct else x)
        assert not status, (n, status)

    # A rejected direct input must never fall back to reading it as FP32.
    assert launch(direct, 511, bf16) and launch(direct, 4097, bf16)
    assert launch(direct, 512, bf16.flatten()[1:])
    if not enabled:
        assert launch(direct, 512, bf16)

    for n in (1, 8, 128, 511, 512, 513, 1024, 1537, 2047, 2048, 2049, 4095, 4096, 4097):
        valid = (ids[:n] >= 0) & (ids[:n] < 256)
        run(ref, n)
        expected = mid[:n][valid], out[:n].clone()
        # The decode ABI must never use any storage after the intermediate.
        stop = n * 8 * 512
        scratch[stop:stop + 32].fill_(123.0)
        run(decode, n)
        assert torch.equal(out[:n], expected[1]) and (scratch[stop:stop + 32] == 123).all()
        fast = enabled and 512 <= n <= 4096
        if fast:
            stop += n * 8 * 2048
        scratch[stop:stop + 32].fill_(123.0)
        mid[:n].fill_(torch.nan)
        out.fill_(torch.nan)
        run(candidate, n)
        assert (scratch[stop:stop + 32] == 123).all()
        assert mid[:n][~valid].isnan().all()
        if n > 33:
            assert (out[33] == 0).all()
        report = []
        for name, actual, want in zip(("mid", "out"), (mid[:n][valid], out[:n]), expected):
            if not fast:
                assert torch.equal(actual, want), (name, n)
            rel = (actual - want).norm() / want.norm().clamp_min(1e-20)
            report.append(f"{name}_rel={rel.item():.4g}")
            assert rel < 2e-5, (name, n, rel)
        rounded = (expected[1].bfloat16() != out[:n].bfloat16()).float().mean().item()
        # A different atomic route order must have no effect on a repeated call.
        repeat = out[:n].clone()
        run(candidate, n)
        assert torch.equal(repeat, out[:n]), n
        if fast:
            expected_mid = mid[:n][valid]
            mid[:n].fill_(torch.nan)
            out[:n].fill_(torch.nan)
            run(direct, n)
            assert torch.equal(out[:n], repeat) and torch.equal(mid[:n][valid], expected_mid)
            assert mid[:n][~valid].isnan().all() and (scratch[stop:stop + 32] == 123).all()
        print(n, *report, f"bf16_changed={rounded:.4%}", flush=True)

    # No groups means the final reduction must still produce zeros.
    for n in (512, 2048):
        ids[:n].fill_(-1)
        mid[:n].fill_(torch.nan)
        out[:n].fill_(torch.nan)
        run(candidate, n)
        assert not out[:n].count_nonzero() and mid[:n].isnan().all()

    def bench(op, n):
        run(op, n)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
        events[0].record()
        for event in events[1:]:
            run(op, n)
            event.record()
        events[-1].synchronize()
        return statistics.median(a.elapsed_time(b) for a, b in zip(events, events[1:]))

    ids.random_(256)
    weights.copy_(torch.randn_like(weights).softmax(-1))
    for n in (128, 512, 1024, 2048, 4096):
        old = bench(ref, n)
        new = bench(candidate, n)
        extra = f" direct_ms={bench(direct, n):.4f}" if enabled and n >= 512 else ""
        print(f"n={n} ref_ms={old:.4f} mma_ms={new:.4f} speedup={old/new:.2f}{extra}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        check(args)
