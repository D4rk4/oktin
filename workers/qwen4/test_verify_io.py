"""Short verification against the unfused convolution and group expansion."""
import unittest
from types import SimpleNamespace
import torch

from attention import Attention, Conv


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0),
                     "requires Thor")
class VerifyIO(unittest.TestCase):
    def test_gdn_decay_and_beta_match_torch(self):
        from verify_io import gates

        torch.manual_seed(152)
        bias = torch.randn(32, device="cuda")
        rate = -torch.randn_like(bias).exp()
        for n in range(1, 9):
            ab = torch.randn(n, 64, dtype=torch.bfloat16, device="cuda") * 12
            ab[0, :8] = ab.new_tensor([-100, -20, -1, 0, 1, 19, 20, 100])
            a, b = ab.chunk(2, -1)
            decay, beta = gates(a, b, bias, rate)
            self.assertTrue(torch.equal(decay, (rate * torch.nn.functional.softplus(a.float() + bias)).exp()))
            self.assertTrue(torch.equal(beta, b.float().sigmoid()))
            self.assertTrue(decay.is_contiguous() and beta.is_contiguous())

    def test_strided_rotation_preserves_norm_and_product_rounding(self):
        torch.manual_seed(27)
        a = Attention.__new__(Attention)
        a.d = 256
        a.c = SimpleNamespace(rms_norm_eps=1e-6)
        a.api = SimpleNamespace(thor=True)
        for n in range(1, 9):
            phase = torch.rand(n, 1, 32, device="cuda") * 131072
            angles = (phase.cos().bfloat16().float(), phase.sin().bfloat16().float())
            for h, d in ((16, 256), (2, 256), (4, 128), (1, 128)):
                gain = 1 + torch.randn(d, device="cuda")
                x = torch.randn(n, h, d * 2, device="cuda", dtype=torch.bfloat16)[..., :d]
                flags = dict(index=d == 128, key=h == 1)
                a.api.verify_io = False
                ref = a._rotate(x, gain, angles, **flags)
                a.api.verify_io = True
                self.assertTrue(torch.equal(a._rotate(x, gain, angles, **flags), ref), (n, h))

    def test_strided_convolution_and_partial_rewind(self):
        torch.manual_seed(105)
        w = torch.randn(8192, 1, 4, device="cuda", dtype=torch.bfloat16)
        old = Conv(w)
        new = Conv(w, api=SimpleNamespace(thor=True, verify_io=True))
        self.assertTrue(new.verify_io)
        for n in range(1, 9):
            for accepted in (1, max(1, n // 2), n):
                x = torch.randn(n, 12288, device=w.device, dtype=w.dtype)[:, :8192]
                before, after = [], []
                self.assertTrue(torch.equal(old(x, before), new(x, after)))
                for restore in before + after:
                    restore(accepted)
                self.assertTrue(torch.equal(old.history, new.history))

    def test_expand_mask_after_partial_group(self):
        from verify_io import expand

        for n in range(1, 9):
            for start in range(2043, 2050):
                pos = torch.arange(start, start + n, device="cuda")
                end = (pos + 1) // 4
                ids = torch.arange(511, -1, -1, device=pos.device).repeat(n, 1)
                rows, live = expand(ids, pos)
                offsets = torch.arange(4, device=pos.device)
                complete = (ids[..., None] * 4 + offsets).flatten(1)
                tail = end[:, None] * 4 + offsets[:-1]
                expected = torch.cat((complete < end[:, None] * 4, tail <= pos[:, None]), 1)
                ref = torch.cat((complete, tail), 1).masked_fill(~expected, 0)
                self.assertTrue(torch.equal(expected, live))
                self.assertTrue(torch.equal(ref, rows))
