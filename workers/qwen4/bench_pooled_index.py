"""Report pooled index costs over the 128K prefill schedule on Thor.

Use python3 bench_pooled_index.py for synthetic inputs or pass a tuple
(query, pool) from layer 3 of bench_parity as --tensors. The latter holds
the final block's query rows fixed and truncates its key pool. Timings are
weighted CUDA operator sums, not end-to-end HTTP TTFT. This comparison
covers the 28 blocks that use fast_index when fused_topk is available.
"""
import argparse
import json
import os

import torch

from fast_qsa import select
from pooled_index import select_pooled


def profile(q, keys, *, paired=False, repeats=4):
    if (q.shape != (4096, 4, 128) or q.dtype != torch.bfloat16 or
            keys.shape != (32768, 128) or not q.is_cuda or keys.device != q.device):
        raise ValueError("expected one 4096-row BF16 block and a 32768-group pool on CUDA")
    if os.getenv("OKTIN_Q4_POOLED_INDEX", "0") != "0":
        raise ValueError("leave OKTIN_Q4_POOLED_INDEX unset to measure the original path")
    starts = torch.arange(1, len(q) + 1, device=q.device) // 4
    details = []
    for block in range(5, 33):
        width = block * 1024
        calls = 9 if block <= 30 else 10
        end = starts + (width - 1024)
        inputs = q, keys[:width], end

        def run(fold):
            if fold == 1:
                return select(*inputs, paired=paired)
            return select_pooled(*inputs, paired=paired, fold=fold)

        def bench(fold):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                out = run(fold)
            stop.record()
            stop.synchronize()
            if not torch.equal(ref, out):
                raise AssertionError(f"changed group IDs or order at width={width}, fold={fold}")
            return start.elapsed_time(stop) / repeats

        ref = run(1)
        for f in (2, 4, 8):
            run(f)
        torch.cuda.synchronize()
        forward = {f: bench(f) for f in (1, 2, 4, 8)}
        reverse = {f: bench(f) for f in (8, 4, 2, 1)}
        sizes = {f: width // f + (512 * f if f > 1 else 0) for f in forward}
        details.append(dict(groups=width, calls=calls,
                            ms={f: (forward[f] + reverse[f]) / 2 for f in forward},
                            bytes={f: size * len(q) * 4 for f, size in sizes.items()}))
    total = {}
    for f in (1, 2, 4, 8):
        ms = sum(d["ms"][f] * d["calls"] for d in details)
        written = sum(d["bytes"][f] * d["calls"] for d in details)
        total[f] = dict(ms=round(ms, 3), fp32_score_GiB=written / (1 << 30))
    return dict(blocks=details, total=total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensors")
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    if args.tensors:
        query, pool = torch.load(args.tensors, map_location="cuda", weights_only=True)
    else:
        torch.manual_seed(337)
        query = torch.randn(4096, 4, 128, device="cuda", dtype=torch.bfloat16)
        pool = torch.randn(32768, 128, device="cuda", dtype=query.dtype).float()
    print(json.dumps(profile(query.contiguous(), pool.contiguous(), paired=args.paired)))
