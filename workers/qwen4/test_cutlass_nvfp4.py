"""CUTLASS NVFP4 backend contracts, with CPU layout and dispatch checks."""
import os
import unittest
from unittest.mock import Mock, patch

import torch

from weights import native


class CutlassTest(unittest.TestCase):
    def load(self, device, mode):
        with (patch.dict(os.environ, {"OKTIN_CUDA_NVFP4_MOE": mode}, clear=True),
              patch("weights.C.CDLL", return_value=Mock()),
              patch("torch.cuda.get_device_capability", return_value=device)):
            return native("stub")

    def test_backend(self):
        for device in ((12, 0), (12, 1)):
            with self.subTest(device=device):
                self.assertTrue(self.load(device, "w4a4").cutlass_moe)
                self.assertFalse(self.load(device, "w4a32").cutlass_moe)
        self.assertFalse(self.load((11, 0), "w4a4").cutlass_moe)
        for device in ((8, 9), (10, 0), (12, 2)):
            with self.subTest(device=device), self.assertRaises(RuntimeError):
                self.load(device, "w4a4")

    def test_compact_qsa_does_not_enable_unrelated_fusions(self):
        opts = dict(OKTIN_Q4_FAST_QSA="1", OKTIN_Q4_SHORT_QSA="1", OKTIN_PREFILL_CHUNK="512")
        with (patch.dict(os.environ, opts, clear=True), patch("weights.C.CDLL", return_value=Mock()),
              patch("torch.cuda.get_device_capability", return_value=(12, 1))):
            api = native("stub")
            self.assertTrue(api.fast_qsa and api.short_qsa)
            self.assertFalse(api.fast_index or api.bulk or api.prefill_io)
            os.environ["OKTIN_Q4_FAST_QSA"] = "0"
            self.assertFalse(native("stub").short_qsa)
            os.environ["OKTIN_Q4_FAST_QSA"] = "1"
            os.environ["OKTIN_Q4_FP8_KV"] = "1"
            self.assertFalse(native("stub").fast_qsa)
            os.environ["OKTIN_Q4_FP8_KV"] = "0"
            os.environ["OKTIN_PREFILL_CHUNK"] = "128"
            self.assertFalse(native("stub").fast_qsa)

    def test_cutlass_swiglu_columns(self):
        from w4a4 import W4A4
        m, h = 128, 256
        pack = W4A4(2, h, m, 1, cutlass=True)
        for j in (0, 1):
            w = torch.arange(m * h // 2, dtype=torch.uint8).view(m, -1) + 10 * j
            s = torch.arange(m * h // 16, dtype=torch.uint8).view(m, -1) + j
            pack.load(1, j, w, s, torch.tensor(1.), torch.tensor(2.))
            self.assertTrue(torch.equal(pack.w1[1].chunk(2)[1 - j], w))
            self.assertTrue(torch.equal(pack.sf1[1].chunk(2)[1 - j], s))

    def test_swizzled_scale_bytes(self):
        from w4a4 import _swizzle
        scales = torch.arange(2 * 256 * 16, dtype=torch.int64).view(2, 256, 16).byte()
        dst = _swizzle(scales).view(2, -1)
        for row in (0, 1, 31, 32, 63, 96, 129, 255):
            for col in (0, 3, 4, 15):
                i = ((row // 128 * 4 + col // 4) * 512
                     + (row % 32) * 16 + (row // 32 % 4) * 4 + col % 4)
                self.assertTrue(torch.equal(dst[:, i], scales[:, row, col]))

    def test_short_router_rows(self):
        from types import SimpleNamespace
        from model import MoE
        import torch.nn.functional as F

        cfg = SimpleNamespace(num_experts_per_tok=2, shared_expert_intermediate_size=0)
        weights = Mock()
        weights.linear.return_value = torch.ones(8, 16, dtype=torch.bfloat16)
        stub = Mock(side_effect=lambda x, ids, probs: x)
        stub.mode = "w4a4"
        for width in (1, 3, 8, 9):
            for cutlass in (True, False):
                api = SimpleNamespace(moe_tail=False, cutlass_moe=cutlass, fp32_gates=True)
                with patch("model.Experts", return_value=stub):
                    layer = MoE(weights, "", cfg, api)
                x = torch.zeros(width, 16, dtype=torch.bfloat16)
                with (patch("model.F.linear", wraps=F.linear) as project,
                      patch("w4a4.cutlass_route", return_value=(None, None), create=True)):
                    layer(x)
                    self.assertEqual(len(project.call_args.args[0]), width if cutlass else max(width, 8))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA")
    def test_gate_in_hc(self):
        from gate_math import combine

        torch.manual_seed(4)
        for width in (1, 5, 37):
            x = torch.randn(width, 4, 1024, device="cuda", dtype=torch.bfloat16)
            routed, shared = torch.randn(2, width, 1024, device="cuda", dtype=x.dtype)
            gate = torch.full((width, 1), -0.75, device="cuda", dtype=x.dtype)
            scale = torch.rand(width, 4, 1, device="cuda")
            got = combine(x, routed, scale, shared, gate)
            block = torch.addcmul(routed.float(), shared.float(), gate.float().sigmoid())
            ref = torch.addcmul(x.float(), block[:, None], scale).to(x.dtype)
            self.assertLess(float((got != ref).float().mean()), 0.0001)
            with self.assertRaises(ValueError):
                combine(x, routed, scale, shared, gate.flatten())
