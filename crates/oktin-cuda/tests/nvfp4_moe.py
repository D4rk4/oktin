r"""Compare the packed routed MLP with PyTorch FP32 using a CUDA shared library.

nvcc -O3 -std=c++17 --use_fast_math -arch=sm_110 -Xcompiler -fPIC --shared \
    kernels/nvfp4_moe.cu -o libnvfp4.so
python3 tests/nvfp4_moe.py --suite
python3 tests/nvfp4_moe.py [checkpoint_dir] [--lib ./libnvfp4.so] [--bench --prefill 32]
python3 tests/nvfp4_moe.py [checkpoint_dir] --tcgen05 --prefill 8  # -gencode=arch=compute_110a,code=sm_110a -DOKTIN_TCGEN05
"""

import argparse
import ctypes
import json
import statistics
import struct
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn.functional import silu


def load_experts(root, hidden, intermediate, count):
    if root:
        from safetensors import safe_open

        shards = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

        handles = {}

        def read(key):
            path = root / shards[key]
            if path not in handles:
                handles[path] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            return handles[path].get_tensor(key)

    def matrix(i, name, rows, cols):
        prefix = f"model.language_model.layers.0.mlp.experts.{i}.{name}_proj.weight"
        if root:
            w, s, g = (read(prefix + suffix) for suffix in ("", "_scale", "_scale_2"))
        else:
            w = torch.randint(256, (rows, cols // 2), dtype=torch.uint8)
            s = torch.randint(127, (rows, cols // 16), dtype=torch.uint8).view(torch.float8_e4m3fn)
            g = (0.25 + torch.rand(())) * 1e-4 * (2048 / cols)**0.5
        assert w.dtype == torch.uint8 and w.shape == (rows, cols // 2), prefix
        assert s.dtype == torch.float8_e4m3fn and s.shape == (rows, cols // 16), prefix
        assert g.dtype == torch.float32 and g.numel() == 1, prefix
        return w.contiguous().cuda(), s.contiguous().cuda(), g.item()

    with ExitStack() as stack:
        return [(matrix(i, "gate", intermediate, hidden), matrix(i, "up", intermediate, hidden),
                 matrix(i, "down", hidden, intermediate)) for i in range(count)]


def e2m1_table():
    values = [0., .5, 1., 1.5, 2., 3., 4., 6.]
    return torch.tensor(values + [-v for v in values], device="cuda")


def check_packed_words(decode):
    """Cover every four-nibble permutation independently of the reduction order."""
    hidden, middle = 16, 16384
    # Four packed words per row. An identity input selects exactly one nibble.
    words = torch.arange(65536, device="cuda", dtype=torch.int32)
    up = words.short().view(torch.uint8)
    gate, down = torch.full_like(up, 0x22), torch.zeros_like(up)
    scales = torch.full((middle,), 0x38, dtype=torch.uint8, device="cuda")  # E4M3FN +1
    # SiLU(128) rounds to 128, so all expected scratch values are exact.
    table = b"".join(struct.pack("=QQf4x", w.data_ptr(), scales.data_ptr(), g)
                     for w, g in ((gate, 128.), (up, 1.), (down, 1.)))
    desc = torch.tensor(list(table), dtype=torch.uint8, device="cuda")
    x = torch.eye(hidden, device="cuda")
    ids = torch.zeros(hidden, dtype=torch.int32, device="cuda")
    weights = torch.ones(hidden, device="cuda")
    mid = x.new_full((hidden, middle), torch.nan)
    out = torch.empty_like(x)
    rc = decode(desc.data_ptr(), 1, x.data_ptr(), ids.data_ptr(), weights.data_ptr(),
                mid.data_ptr(), out.data_ptr(), hidden, 1, hidden, middle,
                torch.cuda.current_stream().cuda_stream)
    assert rc == 0, rc
    shifts = torch.arange(0, 16, 4, device="cuda")
    codes = ((words[:, None] >> shifts) & 15).view(middle, hidden)
    assert torch.equal(mid.T, 128 * e2m1_table()[codes]), "wrong E2M1 sign, magnitude or nibble order"


def tile_matrix(w, s, g):
    rows, groups = s.shape

    def tile(t, size):
        return t.view(torch.uint8).view(rows // 64, 64, groups, size).transpose(1, 2).contiguous()

    return tile(w, 8), tile(s, 1), g


def reference(experts, x, ids, weights, intermediate, w4a16=False):
    lut = e2m1_table()

    def project(inputs, matrix):
        w, s, g = matrix
        codes = torch.stack((w & 15, w >> 4), dim=-1).flatten(1)
        decoded = lut[codes.long()] * s.float().repeat_interleave(16, dim=1)
        if w4a16:
            # E2M1 * E4M3FN is exact in BF16. The global FP32 scale follows the dot.
            return (inputs @ decoded.bfloat16().float().T) * g
        return inputs @ (decoded * g).T

    out = torch.zeros_like(x)
    mid = x.new_full((*weights.shape, intermediate), torch.nan)
    for i, (gate, up, down) in enumerate(experts):
        t, k = torch.where(ids == i)
        inputs = x[t]
        act = silu(project(inputs, gate)) * project(inputs, up)
        mid[t, k] = act
        if w4a16:
            act = act.bfloat16().float()
        # A token may have duplicate picks. Each slot has its own coefficient.
        out.index_add_(0, t, weights[t, k, None] * project(act, down))
    return mid, out


def check_guards(decode, buffers, topk, hidden, intermediate, stream):
    for h, m in ((0, intermediate), (hidden, 0), (17, intermediate), (hidden, 17)):
        assert decode(*buffers, 1, topk, h, m, stream) == 1, f"accepted shape {h}x{m}"
    for index in (2, 5):
        shifted = list(buffers)
        shifted[index] += 4
        assert decode(*shifted, 1, topk, hidden, intermediate, stream) == 1, "misaligned buffer"


def benchmark(run, tokens):
    # Reuse the same experts, excluding loading and routing.
    samples = max(20, 500 // tokens)
    for _ in range(samples // 5):
        run(tokens)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(samples + 1)]
    events[0].record()
    for event in events[1:]:
        run(tokens)
        event.record()
    events[-1].synchronize()
    times = [a.elapsed_time(b) * 1000 for a, b in zip(events, events[1:])]
    median = statistics.median(times)
    print(f"hot tokens={tokens} n={samples} p50={median:.2f} us "
          f"p95={statistics.quantiles(times, n=20)[-1]:.2f} us "
          f"p50_per_token={median / tokens:.2f} us")


def expert_count(prefill, hidden, intermediate, topk, available):
    if not (1 <= topk <= min(available, 32) and 16 <= hidden <= 32768
            and 16 <= intermediate <= 32768 and hidden % 16 == intermediate % 16 == 0):
        raise ValueError(f"invalid shape {hidden}x{intermediate} topk={topk}")
    # Cycle through up to 128 experts, capping resident packed matrices at 4 GiB.
    capacity = (4 << 30) // (3 * hidden * intermediate * 9 // 16)
    count = min(available, 128, prefill * topk, capacity)
    if count < topk:
        raise ValueError("one route exceeds 4 GiB of packed weights")
    return count


def check(decode, args, hidden, intermediate, topk, available=128, *, tcgen05=False):
    count = expert_count(args.prefill, hidden, intermediate, topk, available)
    experts = load_experts(args.checkpoint, hidden, intermediate, count)
    # Keep packed tensors alive while CUDA uses their addresses in the descriptor table.
    packed = [[tile_matrix(*m) for m in expert] for expert in experts] if tcgen05 else experts
    table = b"".join(struct.pack("=QQf4x", w.data_ptr(), s.data_ptr(), g)
                     for expert in packed for w, s, g in expert)
    desc = torch.tensor(list(table), dtype=torch.uint8, device="cuda")
    # Keep all benchmark routes active. Only the two extra rows have masked routes.
    grouped = (hidden, intermediate, topk) == (2048, 512, 8)
    # Exercise the last 128-token group and a partial second group.
    minimum = (16 if tcgen05 else 131) if grouped else 1
    tokens = max(minimum, args.prefill) + 2
    ids = torch.arange(tokens * topk, dtype=torch.int32).reshape(tokens, topk) % count
    if grouped:
        # Keep the first block spread. In the next, nine picks for expert zero
        # span two groups, including a duplicate in the last row.
        ids[8:16] = torch.arange(topk)
        ids[15, 1] = 0
        if not tcgen05:
            ids[16:32] = 0
    ids = ids.gather(1, torch.rand(ids.shape).argsort(1)).cuda()
    ids[-2, 0] = -1
    ids[-2, 2:3] = count
    ids[-1, ::2] = count
    ids[-1, 1::2] = -1
    x = torch.randn(tokens, hidden, device="cuda")
    if tcgen05:
        x = x.bfloat16().float()
    weights = torch.randn(ids.shape, device="cuda").softmax(-1)
    valid = (ids >= 0) & (ids < count)
    weights[~valid] = torch.nan
    elements = ids.numel() * intermediate
    scratch = x.new_full((elements + (8 * topk * hidden if tcgen05 else 0),), torch.nan)
    mid = scratch[:elements].view(*ids.shape, intermediate)
    out = torch.full_like(x, torch.nan)
    buffers = (desc.data_ptr(), len(experts), x.data_ptr(), ids.data_ptr(), weights.data_ptr(),
               mid.data_ptr(), out.data_ptr())
    stream = torch.cuda.current_stream().cuda_stream
    check_guards(decode, buffers, topk, hidden, intermediate, stream)

    def run(n, ptrs=buffers):
        rc = decode(*ptrs, n, topk, hidden, intermediate, stream)
        if rc:
            raise RuntimeError(f"{decode.__name__} returned CUDA error {rc}")

    run(tokens)
    torch.cuda.synchronize()
    ref_mid, ref_out = reference(experts, x, ids, weights, intermediate, tcgen05)
    assert mid[~valid].isnan().all(), "masked scratch overwritten"
    assert (out[-1] == 0).all(), "fully masked token must produce zeros"
    print(f"{decode.__name__} {args.checkpoint or 'synthetic'} {hidden}x{intermediate} "
          f"tokens={tokens} topk={topk} experts={count}")
    for name, actual, expected in (("gate_up", mid[valid], ref_mid[valid]), ("out", out, ref_out)):
        diff = actual - expected
        rel = diff.norm() / expected.norm()
        print(f"{name} max_abs={diff.abs().max().item():.6g} rel_l2={rel.item():.6g}")
        if tcgen05 and name == "out":
            # FP32 reduction order can cross a BF16 rounding boundary before down.
            assert rel < 1e-3, name
        else:
            assert rel < 2e-5, name
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-5)

    batch_out = out.clone()
    if grouped:
        # Reuse the first scratch row. On Thor the short call puts down
        # workspace directly after this row, overwriting later scratch slots.
        rows = [*range(8, 16), tokens - 2, tokens - 1]
        if not tcgen05:
            rows.extend([16, 31, 127, 128, 130])
        batch_mid = mid[rows]
        # Force the short planner on duplicates and masks, even when the
        # multi-block reference uses a different fallback for large batches.
        for start, width in ((8, 8), (9, 3), (tokens - 2, 2)):
            out[:width].fill_(torch.nan)
            mid[:width].fill_(torch.nan)
            run(width, (desc.data_ptr(), count, x[start].data_ptr(), ids[start].data_ptr(),
                        weights[start].data_ptr(), mid.data_ptr(), out.data_ptr()))
            expected = batch_out[start:start + width]
            assert torch.equal(out[:width].view(torch.int32), expected.view(torch.int32))
        for i, expected in zip(rows, batch_mid):
            mid[0].fill_(torch.nan)
            out[0].fill_(torch.nan)
            run(1, (desc.data_ptr(), count, x[i].data_ptr(), ids[i].data_ptr(),
                    weights[i].data_ptr(), mid.data_ptr(), out.data_ptr()))
            for single, batch in ((mid[0], expected), (out[0], batch_out[i])):
                assert torch.equal(single.view(torch.int32), batch.view(torch.int32)), f"row {i} changed"
    for n in sorted({1, args.prefill}):
        out[:n].fill_(torch.nan)
        mid[:n].fill_(torch.nan)
        if args.bench:
            benchmark(run, n)
        else:
            run(n)
        assert torch.equal(out[:n], batch_out[:n]), "expert output changed with token count"
        if not tcgen05:
            torch.testing.assert_close(out[:n], ref_out[:n], rtol=1e-4, atol=2e-5)


def cases(args):
    if args.checkpoint:
        config = json.loads((args.checkpoint / "config.json").read_text())
        text = config.get("text_config", config)
        k = text["num_experts_per_tok"]
        return [(text["hidden_size"], text["moe_intermediate_size"], k, text.get("num_experts", k))]
    if args.suite:
        return [(16, 16, 1), (272, 80, 3), (80, 272, 32), (2048, 512, 8), (4096, 1024, 4)]
    return [(args.hidden, args.intermediate, args.topk)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path)
    parser.add_argument("--lib", default="./libnvfp4.so")
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--intermediate", type=int, default=512)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--suite", action="store_true", help="run synthetic shapes and route counts")
    parser.add_argument("--tcgen05", action="store_true", help="also check grouped Thor W4A16")
    parser.add_argument("--bench", action="store_true", help="time hot routes with CUDA events")
    parser.add_argument("--prefill", type=int, default=1, help="also test N fully routed tokens")
    args = parser.parse_args()
    if args.suite and args.checkpoint:
        parser.error("--suite uses synthetic weights only")
    if not 1 <= args.prefill <= 65533:
        parser.error("--prefill must be between 1 and 65533")
    lib = ctypes.CDLL(args.lib)
    decode = lib.oktin_nvfp4_moe_decode
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    decode.argtypes = [ptr, integer, ptr, ptr, ptr, ptr, ptr, integer, integer, integer, integer, ptr]
    decode.restype = integer
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    if args.suite:
        check_packed_words(decode)
    shapes = cases(args)
    if args.tcgen05 and not any(shape[:3] == (2048, 512, 8) for shape in shapes):
        parser.error("--tcgen05 requires hidden=2048, intermediate=512, topk=8")
    for shape in shapes:
        torch.manual_seed(42)
        check(decode, args, *shape)
        if args.tcgen05 and shape[:3] == (2048, 512, 8):
            torch.manual_seed(42)
            tc = lib.oktin_nvfp4_moe_tcgen05
            tc.argtypes, tc.restype = decode.argtypes, decode.restype
            check(tc, args, *shape, tcgen05=True)


if __name__ == "__main__":
    main()
