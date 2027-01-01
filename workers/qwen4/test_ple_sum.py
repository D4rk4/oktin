"""PLE rounds the accumulator before SiLU. GDN rounds each product."""
import unittest

import torch
from torch.nn.functional import silu

from attention import Conv


def expected(rows, history, weights):
    padded = torch.cat((history, rows))
    taps = padded.unfold(0, 10, 1)[..., ::3]
    acc = (taps.float() * weights[:, 0]).sum(-1)
    return silu(acc.bfloat16().float()).bfloat16()


class PLEBoundary(unittest.TestCase):
    def test_round_accumulator(self):
        g = torch.Generator().manual_seed(7)
        w = torch.randn(96, 1, 4, generator=g, dtype=torch.bfloat16)
        x = torch.randn(32, 96, generator=g, dtype=w.dtype)
        conv = Conv(w, 3)
        conv.round_ple_sum = True
        target = expected(x, conv.history, w)
        self.assertFalse(torch.equal(Conv(w, 3)(x), target))
        torch.testing.assert_close(conv(x), target, atol=0, rtol=0)
        undo = []
        want = expected(x[:3], x[-9:], w)
        torch.testing.assert_close(conv(x[:3], undo), want, atol=0, rtol=0)
        undo[0](1)
        self.assertTrue(torch.equal(conv.history, torch.cat((x[-8:], x[:1]))))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA only")
    def test_fused_prefill(self):
        from prefill_io import ple_update
        g = torch.Generator().manual_seed(37)
        def values(*shape):
            return torch.randint(-100, 101, shape, generator=g).div(64).bfloat16().cuda()
        for width in (8192, 10240):
            # Repeat an exact panel so the expectation is independent of reduction order.
            w = values(512, 1, 4).repeat(width // 512, 1, 1)
            conv = Conv(w, 3)
            conv.round_ple_sum = True
            conv.history.copy_(values(9, 512).repeat(1, width // 512))
            source = values(33, 512).repeat(1, width // 512)
            x, gated = values(33, 4, width // 4), values(33, 4, width // 4)
            want = x + (gated + expected(source, conv.history, w).view_as(x))
            actual = ple_update(x, gated, source, conv)
            torch.testing.assert_close(actual, want, atol=0, rtol=0)
            self.assertTrue(torch.equal(conv.history, source[-9:]))
