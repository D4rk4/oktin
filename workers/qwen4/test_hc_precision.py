"""On Thor these shapes exercise all decode and prefill paths for the HC pair."""
import importlib.util
import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0)
                     and importlib.util.find_spec("mjolnir"), "requires the Qwen4Exp Thor build")
class HCPrecision(unittest.TestCase):
    def test_verify_preserves_anchor_reduction(self):
        from gate_math import QuantizedHC

        torch.manual_seed(409)
        x = torch.randn(2048, 8192, device="cuda", dtype=torch.bfloat16)
        up = torch.randn(8192, 256, device=x.device, dtype=x.dtype)
        for width in (256, 272):
            down = torch.randn(width, 8192, device=x.device, dtype=x.dtype)
            pair = QuantizedHC(down, up)
            expected = torch.cat([pair.down(row) for row in x.split(1)])
            for n in range(2, 9):
                got = torch.cat([pair.down(part) for part in x.split(n)])
                self.assertEqual(int((got != expected).sum()), 0, (width, n))

    def test_down_and_up(self):
        from gate_math import QuantizedHC

        torch.manual_seed(308)
        up = torch.randn(8192, 256, device="cuda", dtype=torch.bfloat16)
        for width in (256, 272):
            down = torch.randn(width, 8192, device="cuda", dtype=torch.bfloat16)
            pair = QuantizedHC(down, up)
            for n in (1, 7, 8, 9, 32, 33, 95, 105, 108, 128, 4096):
                with self.subTest(n=n, width=width):
                    for op, weight in ((pair.down, down), (pair.up, up)):
                        x = torch.randn(n, weight.size(1), device=up.device, dtype=up.dtype)
                        ref = torch.nn.functional.linear(x, weight)
                        got = op(x)
                        self.assertEqual(got.dtype, ref.dtype)
                        self.assertEqual(got.shape, ref.shape)
                        self.assertTrue(torch.isfinite(got).all())
                        error = (got.float() - ref.float()).norm() / ref.float().norm()
                        self.assertLess(float(error), .065)
