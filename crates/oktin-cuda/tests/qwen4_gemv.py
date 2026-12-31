r"""Compare single-token and verification BF16 projections with an FP32 reference.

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


def check(lib, w, tokens, bench=False):
    n, h = w.shape
    x = torch.randn(tokens, h, device=w.device, dtype=w.dtype)
    y = x.new_full((tokens, n), torch.nan)
    ptrs = x.data_ptr(), w.data_ptr(), y.data_ptr()
    stream = torch.cuda.current_stream().cuda_stream
    if tokens == 1:
        run, shape, shift = lib.oktin_qwen4_gemv, (n, h), 16
        assert run(*ptrs, 0, h, stream) == 1 and run(*ptrs, n, 1024, stream) == 1
    else:
        run, shape, shift = lib.oktin_qwen4_gemm, (tokens, n, h), 8
        for bad in ((0, n, h), (9, n, h), (tokens, 0, h), (tokens, n-1, h), (tokens, n, 1024)):
            assert run(*ptrs, *bad, stream) == 1
        if torch.cuda.get_device_capability()[0] < 8:
            assert run(*ptrs, *shape, stream) == 801  # cudaErrorNotSupported
            return
    for i, offset in enumerate((shift, shift, 1)):
        shifted = list(ptrs)
        shifted[i] += offset
        assert run(*shifted, *shape, stream) == 1

    def native():
        rc = run(*ptrs, *shape, stream)
        if rc:
            raise RuntimeError(f"{run.__name__} returned CUDA error {rc}")
        return y

    native()
    if tokens > 1:
        single = torch.empty_like(y)
        for token, row in zip(x.split(1), single.split(1)):
            assert run(token.data_ptr(), w.data_ptr(), row.data_ptr(), 1, n, h, stream) == 0
        assert torch.equal(single, y), "verification projection changed with row count"
    # Limit temporary FP32 storage for the vocabulary projection.
    ref = torch.cat([linear(x.float(), part.float()) for part in w.split(4096)], dim=1)
    diff = y.float() - ref
    print(f"T={tokens} N={n} H={h} max_abs={diff.abs().max().item():.5g} "
          f"rel_l2={(diff.norm()/ref.norm()).item():.5g}")
    torch.testing.assert_close(y.float(), ref, rtol=.004, atol=1e-5 if tokens == 1 else 2e-5)
    if bench:
        sweep = torch.zeros(128 << 20, dtype=torch.uint8, device=w.device)
        for label, fn in (("torch", lambda: linear(x, w)), (run.__name__, native)):
            fn()
            cold, hot = time_us(fn, sweep)
            print(f"{label} graph p50 cold={cold:.2f} us hot={hot:.2f} us")


def check_packed(lib):
    # Dense verification can omit the final rows used by the indexer.
    run = lib.oktin_qwen4_gemm_packed
    run.argtypes, run.restype = lib.oktin_qwen4_gemm.argtypes, ctypes.c_int
    w = weights(None, 12352, 2048)
    tiles = w.view(-1, 16, 64, 32).transpose(1, 2).contiguous()
    x = torch.randn(8, 2048, device=w.device, dtype=w.dtype)
    stream = torch.cuda.current_stream().cuda_stream
    for rows in (9216, len(w)):
        for n in range(1, 9):
            ref = x.new_empty((n, rows))
            out = torch.full_like(ref, torch.nan)
            args = n, rows, 2048, stream
            assert lib.oktin_qwen4_gemm(x.data_ptr(), w.data_ptr(), ref.data_ptr(), *args) == 0
            assert run(x.data_ptr(), tiles.data_ptr(), out.data_ptr(), *args) == 0
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    for n, rows, h in ((9, 16, 2048), (1, 17, 2048), (1, 16, 4096), (1, 65536, 2048)):
        assert run(x.data_ptr(), tiles.data_ptr(), out.data_ptr(), n, rows, h, stream) == 1
    print("Packed and row-major attention projections match bit for bit at widths 1..8")


def check_draft(lib):
    # A full signed INT8 dot product fits exactly in FP64. Use INT32 logic
    # for the oracle by converting the resulting exact sum back to FP32.
    run = lib.oktin_qwen4_draft_scores
    run.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    run.restype = ctypes.c_int
    rows = 272
    x, w = [torch.randint(-127, 128, (n, 2048), device="cuda", dtype=torch.int8) for n in (8, rows)]
    sx, sw = [torch.rand(n, device="cuda") for n in (8, rows)]
    x[0].zero_()
    x[1].fill_(-127)
    w[1].fill_(127)
    expected = ((x.double() @ w.double().T).float() * (sx[:, None] * sw)).bfloat16()
    out = torch.empty_like(expected)
    ptrs = [v.data_ptr() for v in (x, sx, w, sw, out)]
    stream = torch.cuda.current_stream().cuda_stream
    for n, r in ((0, rows), (9, rows), (7, rows - 1)):
        assert run(*ptrs, n, r, stream) == 1
    for i in range(len(ptrs)):
        invalid = ptrs.copy()
        invalid[i] += 1
        assert run(*invalid, 7, rows, stream) == 1
    for n in range(1, 9):
        out.fill_(torch.nan)
        assert run(*ptrs, n, rows, stream) == 0
        assert torch.equal(out[:n], expected[:n]) and out[n:].isnan().all()
    print("INT8 draft projection matches scaled integer sums for all blocks 1..8")


def check_logits(lib, weight):
    op = lib.oktin_qwen4_logits
    op.argtypes, op.restype = lib.oktin_qwen4_gemm.argtypes, ctypes.c_int
    n, h = weight.shape
    x = weight.new_empty(8, h).normal_()
    raw = torch.empty(8, n, device=x.device, dtype=torch.float32)
    rounded = x.new_empty(8, n)
    stream = torch.cuda.current_stream().cuda_stream
    args = x.data_ptr(), weight.data_ptr()
    for dims in ((0, n, h), (9, n, h), (1, 16, h), (8, n - 1, h), (8, n, 1024)):
        assert op(*args, raw.data_ptr(), *dims, stream) == 1
    assert op(*args, raw.data_ptr() + 2, 1, n, h, stream) == 1
    assert lib.oktin_qwen4_gemm(*args, rounded.data_ptr(), 8, n, h, stream) == 0
    assert op(*args, raw.data_ptr(), 8, n, h, stream) == 0
    assert torch.equal(raw.bfloat16(), rounded) and (raw != rounded).any()
    ref = raw.clone()
    for length in range(1, 9):
        raw.fill_(torch.nan)
        assert op(*args, raw.data_ptr(), length, n, h, stream) == 0
        assert torch.equal(raw[:length], ref[:length]) and raw[length:].isnan().all()
    print("FP32 vocabulary scores match across verification widths")


def check_hc(lib, rows, bench):
    # The 260-row case has four injection outputs in a partial MMA tile.
    w = weights(None, rows, 8192)
    x = torch.randn(8, 8192, dtype=w.dtype, device=w.device)
    stream = torch.cuda.current_stream().cuda_stream

    def native(values):
        out = x.new_full((len(values), rows), torch.nan)
        rc = lib.oktin_qwen4_gemm(values.data_ptr(), w.data_ptr(), out.data_ptr(),
                                  len(values), rows, 8192, stream)
        if rc:
            raise RuntimeError(f"CUDA hyper-connection projection returned {rc}")
        return out

    exact = torch.cat([native(t) for t in x.split(1)])
    ref = linear(x.float(), w.float())
    torch.testing.assert_close(exact.float(), ref, rtol=.004, atol=3e-5)
    for count in range(2, 9):
        assert torch.equal(native(x[:count]), exact[:count])
    print(f"HC {rows}x8192 matches single-token projections for all blocks 1..8")
    if bench:
        sweep = torch.zeros(128 << 20, dtype=torch.uint8, device=w.device)
        for label, fn in (("torch", lambda: linear(x, w)), ("hc_down", lambda: native(x))):
            cold, hot = time_us(fn, sweep)
            print(f"{label} graph p50 cold={cold:.2f} us hot={hot:.2f} us")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", default="./libgemv.so")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    lib = ctypes.CDLL(args.lib)
    for run, dims in ((lib.oktin_qwen4_gemv, 2), (lib.oktin_qwen4_gemm, 3)):
        run.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * dims + [ctypes.c_void_p]
        run.restype = ctypes.c_int
    torch.manual_seed(101)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        if torch.cuda.get_device_capability()[0] >= 8:
            check_packed(lib)
            check_draft(lib)
            for rows in (256, 260):
                check_hc(lib, rows, args.bench)
        check(lib, weights(None, 1, 2048), 1)
        check(lib, weights(None, 257, 4096), 1)
        for t in range(2, 9):
            check(lib, weights(None, 16, 2048), t)
        check(lib, weights(None, 65536, 4096), 3)
        for n, h in ((2048, 4096), (8192, 2048), (12352, 2048), (248320, 2048)):
            w = weights(args.checkpoint, n, h)
            if n == 248320 and torch.cuda.get_device_capability()[0] >= 8:
                check_logits(lib, w)
            for t in ((1, 7, 8) if n == 248320 else (1, 8)):
                check(lib, w, t, args.bench)


if __name__ == "__main__":
    main()
