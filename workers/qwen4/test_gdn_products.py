"""Regression for the per-tap rounding boundary of Qwen4 GDN."""
import unittest
from types import SimpleNamespace

import torch

from attention import Conv


def reference(x, taps, history):
    padded = torch.cat((history, x))
    acc = torch.zeros_like(x, dtype=torch.float32)
    for i, weight in enumerate(taps):
        acc.add_((padded[i:i + len(x)] * weight).float())
    return (acc / (1 + torch.exp(-acc))).bfloat16()


class Products(unittest.TestCase):
    def test_round_before_accumulation(self):
        torch.manual_seed(47)
        weights = torch.randn(192, 1, 4, dtype=torch.bfloat16)
        x = torch.randn(31, 256, dtype=weights.dtype)[:, :192]
        layer = Conv(weights, bf16_product=True)
        target = reference(x, layer.w, layer.history)
        self.assertFalse(torch.equal(Conv(weights)(x), target))
        torch.testing.assert_close(layer(x), target, atol=0, rtol=0)

    def test_strided_history_and_rollback(self):
        generator = torch.Generator().manual_seed(151)
        w = torch.randn(97, 1, 4, dtype=torch.bfloat16, generator=generator)
        x = torch.randn(13, 194, dtype=w.dtype, generator=generator)[:, ::2]
        layer = Conv(w, bf16_product=True)
        layer(x[:4])
        undo = []
        want = reference(x[4:], w[:, 0].T, x[1:4])
        torch.testing.assert_close(layer(x[4:], undo), want, atol=0, rtol=0)
        self.assertTrue(torch.equal(layer.history, x[-3:]))
        undo[0](2)
        self.assertTrue(torch.equal(layer.history, x[3:6]))

    def test_default_fp32_products(self):
        g = torch.Generator().manual_seed(175)
        w = torch.randn(51, 1, 4, dtype=torch.bfloat16, generator=g)
        x = torch.randn(8, 51, dtype=w.dtype, generator=g)
        for dilation in (1, 2):
            data = torch.nn.functional.pad(x, (0, 0, dilation * 3, 0))
            taps = data.unfold(0, dilation * 3 + 1, 1)[..., ::dilation]
            acc = (taps.float() * w[:, 0]).sum(-1)
            want = torch.nn.functional.silu(acc).to(w.dtype)
            torch.testing.assert_close(Conv(w, dilation)(x), want, atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA only")
    def test_history_and_reference(self):
        try:
            from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
        except ImportError:
            self.skipTest("reference operator unavailable")
        torch.manual_seed(71)
        for width in (8192, 10240):
            w = torch.randn(width, 1, 4, device="cuda", dtype=torch.bfloat16)
            layer = Conv(w, api=SimpleNamespace(thor=True, verify_io=True),
                         bf16_product=True)
            for n in (1, 2, 3, 5, 8, 103, 128, 513, 2112, 3200):
                x = torch.randn(n, width + 128, device=w.device, dtype=w.dtype)[:, :width]
                before = layer.history.clone()
                state = w.new_zeros(2, 3, width)
                state[1].copy_(before)
                ix = torch.ones(1, device=w.device, dtype=torch.int32)
                target = causal_conv1d_fn(x.contiguous().clone().T, w[:, 0], None,
                                          state.transpose(1, 2), ix.new_tensor([0, n]), ix,
                                          ix.bool(), activation="silu").T
                undo = [] if n in (1, 2, 5, 8) else None
                torch.testing.assert_close(layer(x, undo), target, atol=0, rtol=0)
                self.assertTrue(torch.equal(state[1], layer.history))
                if undo is not None:
                    undo[0](n // 2)
                    want = torch.cat((before, x[:n // 2]))[-3:]
                    self.assertTrue(torch.equal(layer.history, want))


if __name__ == "__main__":
    unittest.main()
