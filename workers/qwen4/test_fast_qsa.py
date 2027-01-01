"""Sparse prefill checks. Run with python3 -m unittest test_fast_qsa."""
import importlib.util
import unittest

import torch


class SparseReference:
    def check_reductions(self, dtype, *, grouped=False, kv=2):
        from fast_qsa import prefill
        from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
        if not grouped:
            from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import expand_qsa_block_indices

        rng = torch.Generator(device="cuda").manual_seed(1877)

        def data(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=rng)

        cache = data(128, 64, kv, 512).to(dtype)
        k, v = cache.chunk(2, -1)
        keys, values = (t.contiguous().view(-1, kv, 256) for t in (k, v))
        pages = torch.arange(len(cache), device="cuda", dtype=torch.int32)[None]
        widths = (1, 2, 4, 8, 16, 103, 512) if grouped else (1, 8, 103, 512)
        for heads in ((8,) if kv == 1 else (16, 24)):
            for n in widths:
                with self.subTest(heads=heads, rows=n, kv=kv):
                    q, gate = data(n, heads, 256), data(n, heads, 256)
                    pos = torch.arange(6145, 6145 + n, device=q.device)
                    scores = torch.rand(n, 1400, device=q.device, generator=rng)
                    groups = scores.topk(512, sorted=False).indices.contiguous()
                    if grouped:
                        packed = groups.int()
                        kwargs = dict(positions=pos, compress_ratio=4)
                    else:
                        packed = torch.empty((n, 2052), device=q.device, dtype=torch.int32)
                        expand_qsa_block_indices(groups.int(), pos.int(), ((pos + 1) // 4).int(),
                                                 4, 2048, packed)
                        kwargs = {}
                    ref = qsa_sparse_paged_attention(
                        q, k, v, packed, pages, packed.new_zeros(n), n > 8,
                        k_scale=1., v_scale=1., output_gate=gate, **kwargs)
                    y = prefill(q, gate, keys, values, groups, pos, grouped=grouped).reshape_as(ref)
                    err = (y.float() - ref.float()).norm() / ref.float().norm()
                    self.assertLess(float(err), 5e-5)


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 1)
                     and importlib.util.find_spec("triton") and importlib.util.find_spec("vllm"),
                     "requires the grouped QSA reference and Triton")
class GroupedQSA(SparseReference, unittest.TestCase):
    def test_grouped_bf16_reductions(self):
        for kv in (1, 2):
            self.check_reductions(torch.bfloat16, grouped=True, kv=kv)


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0)
                     and importlib.util.find_spec("triton"), "requires Thor and Triton")
class FastQSA(SparseReference, unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("vllm"), "requires the vLLM reference")
    def test_reference_sparse_reductions(self):
        self.check_reductions(torch.bfloat16)

    @unittest.skipUnless(importlib.util.find_spec("vllm"), "requires the vLLM reference")
    def test_reference_e4m3_reductions(self):
        self.check_reductions(torch.float8_e4m3fn)

    def test_e4m3_cache_write(self):
        from fast_qsa import store_fp8

        for n in (1, 8, 103, 4096):
            source = torch.randn(n, 2 * 512 + 17, device="cuda", dtype=torch.bfloat16)
            source[:, :2] = 512
            source[:, 512:514] = -512
            k, v = source[:, :1024].view(n, 2, 2, 256).unbind(1)
            pos = torch.arange(n, device="cuda") * 2 + 1
            keys = torch.zeros(n * 2, 2, 256, device="cuda", dtype=torch.float8_e4m3fn)
            values = torch.zeros_like(keys)
            store_fp8(k, v, keys, values, pos)
            for x, got in ((k, keys), (v, values)):
                ref = x.clamp(-448, 448).to(got.dtype).bfloat16()
                self.assertTrue(torch.equal(got[1::2].bfloat16(), ref))
                self.assertEqual(torch.count_nonzero(got[::2].view(torch.uint8)).item(), 0)

    def test_strided_main_qk_matches_rotary_after_bf16_norm(self):
        from attention import norm, rotary
        from fast_qsa import prepare

        torch.manual_seed(337)
        gain = torch.randn(256, device="cuda").bfloat16().float() + 1
        phase = torch.randn(513, 1, 32, device=gain.device)
        angles = phase.cos().bfloat16().float(), phase.sin().bfloat16().float()
        for h, k in ((16, 2), (24, 2)):
            raw = torch.randn(513, h * 512 + k * 512 + 640, device=gain.device, dtype=torch.bfloat16)
            q = raw[:, :h * 512].view(513, h, 512)[..., :256]
            key = raw[:, h * 512:h * 512 + k * 256].view(513, k, 256)
            for x in (q, key):
                ref = rotary(norm(x, gain, 1e-6), angles)
                output = prepare(x, gain, angles, 1e-6)
                self.assertTrue(output.is_contiguous())
                self.assertLess(float((output.float() - ref).norm() / ref.float().norm()), 1e-4)

    def test_row_e4m3_preserves_zeros_and_scale(self):
        from gate_math import RowFP8

        torch.manual_seed(301)
        x = torch.randn(512, 2048, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(256, 2048, device=x.device, dtype=x.dtype)
        x[0] = 0
        x[1] *= 1e-4
        w[2] = 0
        y = RowFP8(w)(x)
        ref = x.float() @ w.float().T
        self.assertEqual(y.dtype, x.dtype)
        self.assertFalse(y[0].any())
        self.assertFalse(y[:, 2].any())
        rel = (y.float() - ref).norm(dim=1)[1:] / ref.norm(dim=1)[1:]
        self.assertLess(float(rel.max()), .06)

    @unittest.skipUnless(importlib.util.find_spec("vllm"), "requires the persistent top-k operator")
    def test_paired_reduction_changes_only_the_boundary_tie(self):
        from fast_qsa import select

        # At 2**24 a unit addition is a midpoint. Two separate unit additions
        # round away, while a pair sums to a representable increment.
        q = torch.zeros(512, 4, 128, device="cuda", dtype=torch.bfloat16)
        q[:, :, :4] = torch.eye(4, device=q.device)
        keys = q.new_zeros(516, 128)
        keys[:511, 0] = 2 ** 25
        keys[511, :4] = q.new_tensor([2 ** 24, 1, 0, 1])
        keys[512, 0] = 2 ** 24
        keys[512, 1] = 2
        end = torch.full((len(q),), 516, dtype=torch.long, device=q.device)
        serial, paired = select(q, keys, end), select(q, keys, end, paired=True)
        self.assertTrue((serial[:, -1] == 512).all())
        self.assertTrue((paired[:, -1] == 511).all())
        self.assertTrue(torch.equal(serial[:, :-1], paired[:, :-1]))

    @unittest.skipUnless(importlib.util.find_spec("vllm"), "requires the persistent top-k operator")
    def test_selected_ids_and_order(self):
        from fast_qsa import select
        from weights import _gather_order

        if not _gather_order():
            self.skipTest("active PyTorch backend uses a different unsorted top-k order")
        n = 515
        q = torch.zeros(n, 4, 128, device="cuda", dtype=torch.bfloat16)
        q[:, :, 0] = 1
        q[::3].zero_()  # every score is equal, even across a 65536-wide row
        for m in (512, 513, 4097, 65536):
            with self.subTest(groups=m):
                ids = torch.arange(m, device="cuda")
                keys = q.new_zeros(m, 128)
                keys[:, 0] = (ids % 137 == 3).float() * 2 - 1
                keys[-1, 0] = 4
                end = ids.new_full((n,), m)
                end[:5] = ids.new_tensor([0, 3, 511, 512, m - 1])
                # Integer inputs make these scores exactly representable.
                # A dot accumulates into +0. A single 0 * negative key
                # would produce -0, which CUDA top-k ranks below +0.
                scores = q[:, :, 0].float().sum(1, keepdim=True) * keys[:, 0].float()
                scores = torch.where(scores > 0, scores, 0.)
                scores.masked_fill_(ids[None, :] >= end[:, None], -torch.inf)
                expected = scores.topk(512, sorted=False).indices
                actual = select(q, keys.float(), end)
                self.assertEqual(actual.dtype, torch.int64)
                self.assertTrue(torch.equal(actual, expected))

    @unittest.skipUnless(importlib.util.find_spec("vllm"), "requires the persistent top-k operator")
    def test_pooling_preserves_partial_ranges_and_cutoff_ties(self):
        from pooled_index import select_pooled

        n = 515
        q = torch.zeros(n, 4, 128, device="cuda", dtype=torch.bfloat16)
        q[:, :, 0] = 1
        q[::3].zero_()
        for width in (4097, 32768, 65536):
            ids = torch.arange(width, device=q.device)
            pool = q.new_zeros(width, 128)
            # Multiple winners can come from the same range. The isolated
            # last key can only enter after the final group closes.
            pool[:240, 0] = 4
            pool[512::7, 0] = 2
            pool[-1, 0] = 8
            end = ids.new_full((n,), width)
            end[:6] = ids.new_tensor([0, 511, 512, 513, 2047, width - 1])
            scores = q[:, :, 0].float().sum(1, keepdim=True) * pool[:, 0].float()
            scores.masked_fill_(ids[None, :] >= end[:, None], -torch.inf)
            expected = scores.topk(512, sorted=False).indices
            for fold in (2, 4, 8):
                actual = select_pooled(q, pool.float(), end, fold=fold)
                self.assertTrue(torch.equal(actual, expected), (width, fold))

    def test_order_finds_earlier_ties_across_tiles(self):
        from fast_qsa import _order

        # A top-k implementation can return any three of these five ties.
        # The scan must pass through an empty tile to recover the third.
        scores = torch.zeros(1, 2048, device="cuda")
        ties = torch.tensor([133, 520, 1543, 2000, 2040], device="cuda")
        high = torch.arange(530, 1039, device="cuda")
        scores[0, ties] = 1
        scores[0, high] = 2
        winners = torch.cat((ties[-3:], high)).flip(0).int()
        end = winners.new_tensor([scores.size(1)])
        out = high.new_empty(512)
        _order[(1,)](scores, winners, end, out, scores.size(1), 512, num_warps=4)
        self.assertTrue(torch.equal(out, torch.cat((high, ties[:3]))))

    def test_compact_causal_groups_and_gate(self):
        from fast_qsa import prefill

        rng = torch.Generator(device="cuda").manual_seed(147)
        pos = torch.tensor([0, 1, 2, 3, 2047, 2048, 2049, 2050, 2063, 2066], device="cuda")
        n = len(pos)

        def data(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=rng)

        # Include single-token, partial and full rows. In the last two
        # rows exclude four interior groups and reorder the shortlist.
        groups = torch.arange(512, device="cuda").expand(n, -1).clone()
        groups[-2:, 137:] += 4
        groups[-2:] = groups[-2:].flip(1)
        for h, kv in ((16, 2), (24, 2), (15, 3), (17, 1)):
            with self.subTest(heads=h, kv=kv):
                q = data(n, h, 256)
                gate = data(n, (h + kv) * 512 + 640)[:, :h * 512].view(n, h, 512)[..., 256:]
                keys, values = data(2072, kv, 256), data(2072, kv, 256)
                keys[2067:] = values[2067:] = torch.nan
                result = prefill(q, gate, keys, values, groups, pos).view_as(q)
                self.assertTrue(torch.isfinite(result).all())
                # Exercise a single-token decode and the full verify width.
                # Empty splits, the open tail and the last query group all matter.
                split = prefill(q[-8:], gate[-8:], keys, values, groups[-8:], pos[-8:]).view_as(q[-8:])
                one = prefill(q[-1:], gate[-1:], keys, values, groups[-1:], pos[-1:])
                self.assertTrue(torch.equal(one, split[-1:].reshape_as(one)))
                # Dense FP32 softmax over exactly the visible tokens.
                for row, end in enumerate((pos + 1).tolist()):
                    ids = torch.arange(end, device=q.device)
                    if row >= n - 2:
                        ids = ids[(ids < 137 * 4) | (ids >= 141 * 4)]
                    k, v = (t[ids].float().transpose(0, 1) for t in (keys, values))
                    z = (q[row].float().view(kv, h // kv, 256) @ k.transpose(1, 2)) / 16
                    ref = (z.softmax(-1) @ v).view(h, 256).bfloat16()
                    ref = (ref.float() * gate[row].float().sigmoid()).bfloat16()
                    error = (result[row].float() - ref.float()).norm() / ref.float().norm()
                    self.assertLess(float(error), .008)
                    if row >= n - 8:
                        err = (split[row - n].float() - ref.float()).norm() / ref.float().norm()
                        self.assertLess(float(err), .008)


if __name__ == "__main__":
    unittest.main()
