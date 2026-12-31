r"""Compare single-token BF16 projections with an FP32 reference.

nvcc -O3 -std=c++17 --use_fast_math -arch=sm_110 -Xcompiler -fPIC --shared \
    kernels/qwen4_gemv.cu -o libgemv.so
python3 tests/qwen4_gemv.py [--lib ./libgemv.so] [--bench] [--checkpoint /model]
"""

import argparse
import ctypes
import json
from pathlib import Path
from statistics import median

import torch
from torch.nn.functional import linear


def weights(root, n, h):
    if not root or n < 2048:
        return torch.empty(n, h, device="cuda", dtype=torch.bfloat16).normal_(std=.02)
    from safetensors import safe_open
    shards = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

    def get(name):
        with safe_open(root / shards[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    prefix = "model.language_model." if "model.language_model.embed_tokens.weight" in shards else "model."
    if n == 248320:
        w = get("lm_head.weight" if "lm_head.weight" in shards else prefix + "embed_tokens.weight")
    else:
        names = {12352: ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"),
                 8192: ("in_proj_qkv",), 2048: ("out_proj",)}
        w = torch.cat([get(prefix + "layers.0.linear_attn." + name + ".weight") for name in names[n]])
    if w.dtype != torch.bfloat16 or w.shape != (n, h):
        raise ValueError(f"expected BF16 weights [{n}, {h}]")
    return w.contiguous().cuda()


def time_us(fn, sweep):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = fn()
    for _ in range(4):
        graph.replay()
    marks = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(25)]
    times = []
    for cold in (True, False):
        for start, end in marks:
            if cold:
                sweep.add_(1)
            start.record()
            graph.replay()
            end.record()
        marks[-1][1].synchronize()
        times.append(median(start.elapsed_time(end) * 1000 for start, end in marks))
    assert torch.isfinite(result).all()
    return times


def check(gemv, w, bench):
    n, h = w.shape
    x = torch.randn(1, h, device=w.device, dtype=w.dtype)
    y = x.new_full((1, n), torch.nan)
    ptrs = x.data_ptr(), w.data_ptr(), y.data_ptr()
    stream = torch.cuda.current_stream().cuda_stream
    for i, offset in enumerate((16, 16, 1)):
        shifted = list(ptrs)
        shifted[i] += offset
        assert gemv(*shifted, n, h, stream) == 1
    assert gemv(*ptrs, 0, h, stream) == 1 and gemv(*ptrs, n, 1024, stream) == 1

    def native():
        rc = gemv(*ptrs, n, h, stream)
        if rc:
            raise RuntimeError(f"CUDA GEMV error {rc}")
        return y

    native()
    # Limit temporary FP32 storage for the vocabulary projection.
    ref = torch.cat([linear(x.float(), part.float()) for part in w.split(4096)], dim=1)
    diff = y.float() - ref
    print(f"N={n} H={h} max_abs={diff.abs().max().item():.5g} rel_l2={(diff.norm()/ref.norm()).item():.5g}")
    torch.testing.assert_close(y.float(), ref, rtol=.004, atol=1e-5)
    if bench and n >= 2048:
        sweep = torch.zeros(128 << 20, dtype=torch.uint8, device=w.device)
        for label, fn in (("torch", lambda: linear(x, w)), ("gemv", native)):
            fn()
            cold, hot = time_us(fn, sweep)
            print(f"{label} graph p50 cold={cold:.2f} us hot={hot:.2f} us")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", default="./libgemv.so")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    gemv = ctypes.CDLL(args.lib).oktin_qwen4_gemv
    gemv.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    gemv.restype = ctypes.c_int
    torch.manual_seed(101)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for n, h in ((1, 2048), (257, 4096), (2048, 4096), (8192, 2048), (12352, 2048), (248320, 2048)):
            check(gemv, weights(args.checkpoint, n, h), args.bench)


if __name__ == "__main__":
    main()
