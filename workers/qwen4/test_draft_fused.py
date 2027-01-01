"""Short proposal arithmetic against independent PyTorch expressions."""
import unittest

import torch
import torch.nn.functional as F


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0),
                     "requires Thor")
class DraftFused(unittest.TestCase):
    def test_taps_keep_bf16_rounding(self):
        from draft_fused import taps

        torch.manual_seed(337)
        for group in (32, 64, 128, 256):
            x, residual = torch.randn(2, 8, 2048, device="cuda", dtype=torch.bfloat16)
            base = torch.randn(2, 2, 2048 // group, group, device=x.device, dtype=x.dtype)
            delta = torch.randn(8, 4 * (2048 // group), device=x.device, dtype=x.dtype)
            before, after = (base + delta.view(8, 2, 2, -1, 1)).flatten(-2).unbind(1)
            for weights, skip in ((before, None), (after, residual)):
                y = weights[:, 0] * x
                y[1:] += weights[1:, 1] * x[:-1]
                expected = y if skip is None else skip + y
                self.assertTrue(torch.equal(taps(x, base, delta, skip), expected))

    def test_rms_and_swiglu(self):
        from attention import norm
        from draft_fused import rms, swiglu

        x = torch.randn(8, 2048, device="cuda", dtype=torch.bfloat16)
        x[0].zero_()
        gain = torch.randn(2048, device=x.device, dtype=x.dtype)
        torch.testing.assert_close(rms(x, gain, 1e-6), norm(x, gain, 1e-6),
                                   rtol=.01, atol=.001)
        for width in (2048, 6144):
            both = torch.randn(8, 2 * width, device=x.device, dtype=x.dtype)
            gate, up = both.chunk(2, -1)
            expected = F.silu(gate) * up
            self.assertTrue(torch.equal(swiglu(both), expected))

    def test_path_follows_predecessor_and_earliest_tie(self):
        from draft_fused import walk

        ids = torch.arange(112, device="cuda").view(7, 16)
        for tied in (False, True):
            scores = torch.randn(7, 16, 16, device=ids.device)
            if tied:
                scores[:, :, 5] = scores[:, :, 11] = 100
            ids_ref, conf_ref = [], []
            previous = 0
            for i, row in enumerate(scores):
                choices = row[previous]
                previous = int(choices.argmax())
                ids_ref.append(ids[i, previous])
                conf_ref.append(choices.softmax(0).amax())
            out, conf = walk(scores, ids)
            self.assertTrue(torch.equal(out, torch.stack(ids_ref)))
            torch.testing.assert_close(conf, torch.stack(conf_ref), rtol=1e-5, atol=1e-6)
