r"""Compare hyper-connection norm and gated mean with PyTorch, excluding the projections.

nvcc -O3 -std=c++17 --use_fast_math -arch=sm_110 -Xcompiler -fPIC --shared \
    kernels/qwen4_hc.cu -o libhc.so
python3 tests/qwen4_hc.py [--lib ./libhc.so] [--bench]
"""

import argparse
import ctypes
import statistics

import torch


def graph_us(fn):
    # Amortize Python replay overhead by capturing 32 pairs per graph.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(32):
            result = fn()
    for _ in range(5):
        graph.replay()
    marks = [torch.cuda.Event(enable_timing=True) for _ in range(31)]
    marks[0].record()
    for mark in marks[1:]:
        graph.replay()
        mark.record()
    marks[-1].synchronize()
    assert torch.isfinite(result).all()
    return statistics.median(a.elapsed_time(b) * 1000 / 32 for a, b in zip(marks, marks[1:]))


def check(lib, t, c, h, bench=False):
    x = torch.randn(t, c, h, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(x)
    gain = 1 + 0.25 * torch.randn(c, h, device="cuda")
    if t > 1:
        x[0].zero_()
        x[1] *= 1e-4
        gate[1, :, ::2] = 20
        gate[1, :, 1::2] = -20
    eps = 1e-6
    streams = torch.full_like(x, torch.nan)
    out = x.new_full((t, h), torch.nan)
    stream = torch.cuda.current_stream().cuda_stream
    norm_args = (x.data_ptr(), gain.data_ptr(), streams.data_ptr(), t, c, h, eps, stream)
    mix_args = (streams.data_ptr(), gate.data_ptr(), out.data_ptr(), t, c, h, stream)

    def native():
        rc = lib.oktin_qwen4_hc_norm(*norm_args) or lib.oktin_qwen4_hc_mix(*mix_args)
        if rc:
            raise RuntimeError(f"CUDA HC error {rc}")
        return out

    def reference():
        y = x.float()
        norm = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * gain).bfloat16()
        return norm, (gate.sigmoid() * norm).mean(1)

    ref_norm, ref_out = reference()
    native()
    # Check mix against identical BF16 inputs even if a reduction rounded differently.
    ref_mix = (gate.sigmoid() * streams).mean(1)
    print(f"T={t} C={c} H={h}", end="")
    for name, actual, expected in (("norm", streams, ref_norm), ("mix", out, ref_mix)):
        diff = actual.float() - expected.float()
        print(f" {name}_unequal={diff.count_nonzero().item()} max_abs={diff.abs().max().item():.5g}", end="")
        torch.testing.assert_close(actual.float(), expected.float(), rtol=0.008, atol=1e-7)
    rel = (out.float() - ref_out.float()).norm() / ref_out.float().norm()
    print(f" pair_rel_l2={rel.item():.5g}")
    assert rel < 5e-4
    if bench:
        before, after = graph_us(lambda: reference()[1]), graph_us(native)
        print(f"graph pair p50 torch={before:.3f} us native={after:.3f} us speedup={before / after:.2f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", default="./libhc.so")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    lib = ctypes.CDLL(args.lib)
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    prefix = [ptr] * 3 + [integer] * 3
    lib.oktin_qwen4_hc_norm.argtypes = prefix + [ctypes.c_float, ptr]
    lib.oktin_qwen4_hc_mix.argtypes = prefix + [ptr]
    torch.manual_seed(42)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        check(lib, 1, 4, 2048, args.bench)
        check(lib, 1, 8, 2048, args.bench)
        check(lib, 128, 4, 2048, args.bench)
        check(lib, 1, 1, 16)
        check(lib, 5, 3, 272)
        check(lib, 2, 16, 32768)


if __name__ == "__main__":
    main()
