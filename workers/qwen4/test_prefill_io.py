"""Arithmetic at each removed memory boundary, including the PLE chunk edge."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from attention import Attention, Conv, Positions


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0)
                     and importlib.util.find_spec("vllm"), "requires vLLM on Thor")
class PrefillIO(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1975)

    def rand(self, *size):
        return torch.randn(*size, dtype=torch.bfloat16, device="cuda")

    def test_strided_gdn_norm_and_pack(self):
        from gate_math import norm_gate
        from prefill_io import gated_fp8
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8

        gain = self.rand(128)
        shapes = [(n, 32) for n in (*range(1, 9), 512, 3968, 4096)]
        for n, heads in [*shapes, (1, 48), (512, 48), (128, 24)]:
            out = self.rand(n, heads, 128)
            out[0].zero_()
            out[1:2].mul_(1e-8)
            z = self.rand(n, 4096 + heads * 256)[:, -heads * 128:]
            for silu in (True, False):
                y = norm_gate(out, z, gain, 1.e-6, silu)
                self.assertEqual(y.shape, z.shape)
                q, s = per_token_group_quant_fp8(y, 128, column_major_scales=True, use_ue8m0=False)
                packed, scales = gated_fp8(out, z, gain, 1.e-6, silu)
                self.assertEqual(s.stride(), scales.stride())
                self.assertTrue(torch.equal(scales, s), int((scales != s).sum()))
                self.assertTrue(torch.equal(packed.view(torch.uint8), q.view(torch.uint8)))

    def test_moe_preserves_product_rounding(self):
        from prefill_io import add_shared
        for width in (2048, 2560, 1536):
            x, y = self.rand(4096, width), self.rand(4096, width)
            g = self.rand(4096, 1).sigmoid()
            for n in (*range(1, 9), 4096):
                self.assertTrue(torch.equal(add_shared(x[:n], y[:n], g[:n]), x[:n] + g[:n] * y[:n]))

    def test_dilated_ple_residual_and_history(self):
        from prefill_io import ple_update
        for n, width in ((512, 2048), (4096, 2048), (512, 2560)):
            weight = self.rand(4 * width, 1, 4)
            conv = Conv(weight, 3)
            ref = Conv(weight, 3)
            for _ in range(2):
                x = self.rand(n, 4, width)
                gated = self.rand(n, 4, width)
                source = self.rand(n, 4 * width)
                expected = x + (gated + ref(source).view_as(gated))
                actual = ple_update(x, gated, source, conv)
                self.assertTrue(torch.equal(actual, expected), int((actual != expected).sum()))
                self.assertTrue(torch.equal(conv.history, ref.history))

    @unittest.skipUnless("OKTIN_NATIVE" in os.environ and "CK" in os.environ, "requires checkpoint")
    def test_append_only_kv_and_first_observed_suffix(self):
        from weights import Weights, native, config

        root = Path(os.environ["CK"])
        c = config(root, 8192)
        p = Positions(c)
        with patch.dict(os.environ, OKTIN_PREFILL_CHUNK="4096", OKTIN_Q4_FAST_QSA="1",
                        OKTIN_Q4_FAST_INDEX="1", OKTIN_Q4_QK_PREP="1"), Weights(root) as w:
            api = native(os.environ["OKTIN_NATIVE"])
            prefix = f"layers.{c.num_hidden_layers - 1}.self_attn."
            full = Attention(w, prefix, c, p, api)
            partial = Attention(w, prefix, c, p, api)
        for start in (0, 4096):
            x = self.rand(4096, c.hidden_size)
            pos = p.ids[start:start + len(x)]
            angles = p.angles(pos)
            expected = full(x, pos, angles, start + len(x))
            if not start:
                with patch.object(partial, "_select", side_effect=AssertionError):
                    partial.append_only(x, pos, angles)
            else:
                actual = partial(x, pos, angles, start + len(x))
                self.assertTrue(torch.equal(actual, expected))
            for name in ("keys", "values", "pool", "raw"):
                self.assertTrue(torch.equal(getattr(full, name), getattr(partial, name)), name)
