"""Bound the Qwen4 index scratch by taking maxima over adjacent groups.

For any range outside the best 512 ranges, each of 512 other ranges
contains a group that beats every member of that range (including the
lower-ID tie break). Recompute just the retained ranges, in source order.
The second top-k therefore sees every winner in the same relative position.

Related work on early filtering by Ziqi Yin, Jianyang Gao, Peiqi Yin,
Jiangneng Li and Gao Cong, LiteTopK https://arxiv.org/abs/2607.11976.
The selector uses vLLM's existing persistent_topk twice. For an overview
of GPU radix selection see Yifei Li, Bole Zhou, Jiejing Zhang, Xuechao
Wei, Yinghan Li and Yingda Chen, RadiK https://arxiv.org/abs/2501.14336.
"""
import torch
import triton
import triton.language as tl

from fast_qsa import _head_sum, _index, _order


@triton.jit
def _refine(Q, K, End, Ranges, Out, M, FOLD: tl.constexpr, B: tl.constexpr, PAIRED: tl.constexpr):
    row = tl.program_id(0)
    dim = tl.arange(0, 128)
    query = tl.load(Q + row * 512 + tl.arange(0, 4)[:, None] * 128 + dim[None, :])
    col = tl.program_id(1) * B + tl.arange(0, B)
    block = tl.load(Ranges + row * 512 + col // FOLD)
    src = block * FOLD + col % FOLD
    live = (src < tl.load(End + row)) & (src < M)
    keys = tl.load(K + tl.where(live, src, 0)[:, None] * 128 + dim[None, :])
    result = _head_sum(query, keys, 1, B, PAIRED)
    score = tl.where(live, tl.reshape(result, (B,)), -float('inf'))
    tl.store(Out + row * (512 * FOLD) + col, score)


@triton.jit
def _expand(Ids, Ranges, Out, FOLD: tl.constexpr):
    row = tl.program_id(0)
    slot = row * 512 + tl.arange(0, 512)
    local = tl.load(Ids + slot)
    block = tl.load(Ranges + row * 512 + local // FOLD)
    tl.store(Out + slot, block * FOLD + local % FOLD)


def select_pooled(q, pool, complete, *, paired=False, fold=4):
    import vllm._custom_ops  # registers persistent_topk

    n, m = len(q), len(pool)
    if fold not in (2, 4, 8) or not 4096 <= m <= 65536:
        raise ValueError("pooled QSA requires 4096..65536 groups and a range of 2, 4 or 8")
    width = triton.cdiv(m, fold * 4) * 4
    slots = 512 * fold
    # Reuse the maxima storage after their IDs have been consumed. Both
    # top-k launches operate on contiguous views of the same workspace.
    scratch = q.new_empty(n * max(width, slots), dtype=torch.float32)
    maxima = scratch[:n * width].view(n, width)
    scores = scratch[:n * slots].view(n, slots)
    winners = q.new_empty((n, 512), dtype=torch.int32)
    ranges, local = torch.empty_like(winners), torch.empty_like(winners)
    workspace = q.new_empty(1 << 20, dtype=torch.uint8)
    keys = pool.bfloat16()
    end = complete.int()
    coarse = (end + fold - 1) // fold
    _index[(triton.cdiv(n, 32), triton.cdiv(m, 1024))](
        q, keys, end, maxima, n, m, width, 32, 64, 16, paired, fold, num_warps=4)
    torch.ops._C.persistent_topk(maxima, coarse, winners, workspace, 512, width)
    _order[(n,)](maxima, winners, coarse, ranges, width, 512, True, num_warps=4)
    _refine[(n, slots // 64)](q, keys, end, ranges, scores, m, fold, 64, paired, num_warps=1)
    valid = end.clamp_max(slots)
    torch.ops._C.persistent_topk(scores, valid, winners, workspace, 512, slots)
    _order[(n,)](scores, winners, valid, local, slots, 512, num_warps=4)
    chosen = complete.new_empty((n, 512))
    _expand[(n,)](local, ranges, chosen, fold, num_warps=2)
    return chosen
