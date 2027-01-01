"""Sparse prefill checks. Run with python3 -m unittest test_fast_qsa on Thor."""
import importlib.util
import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0)
                     and importlib.util.find_spec("triton"), "requires Thor and Triton")
class FastQSA(unittest.TestCase):
    def test_strided_main_qk_matches_rotary_after_bf16_norm(self):
        from attention import norm, rotary
        from fast_qsa import prepare

        torch.manual_seed(337)
        raw = torch.randn(513, 9856, device="cuda", dtype=torch.bfloat16)
        gain = torch.randn(256, device=raw.device).bfloat16().float() + 1
        phase = torch.randn(513, 1, 32, device=raw.device)
        angles = phase.cos().bfloat16().float(), phase.sin().bfloat16().float()
        for x in (raw[:, :8192].view(513, 16, 512)[:, :, :256], raw[:, 8192:8704].view(513, 2, 256)):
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

        # Include single-token, partial and full rows. For the last two,
        # skip four early groups, preserving a non-monotone selection.
        groups = torch.arange(512, device="cuda").expand(n, -1).clone()
        groups[-2:] = groups[-2:].flip(1) + 4
        q = data(n, 16, 256)
        gate = data(n, 9856)[:, :8192].view(n, 16, 512)[:, :, 256:]
        keys, values = data(2072, 2, 256), data(2072, 2, 256)
        keys[2067:] = values[2067:] = torch.nan
        result = prefill(q, gate, keys, values, groups, pos).view_as(q)
        self.assertTrue(torch.isfinite(result).all())
        # A dense FP32 softmax on just the live rows is independent of
        # the kernel's compact expansion and online BF16 probability tiles.
        for row, end in enumerate((pos + 1).tolist()):
            start = 16 if row >= n - 2 else 0
            k, v = (t[start:end].float().transpose(0, 1) for t in (keys, values))
            z = (q[row].float().view(2, 8, 256) @ k.transpose(1, 2)) / 16
            ref = (z.softmax(-1) @ v).view(16, 256).bfloat16()
            ref = (ref.float() * gate[row].float().sigmoid()).bfloat16()
            error = (result[row].float() - ref.float()).norm() / ref.float().norm()
            self.assertLess(float(error), .008)


if __name__ == "__main__":
    unittest.main()
