"""Bit-exact reference for residual, normalization, FP8 packing and stream mixing."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch


class HCDispatch(unittest.TestCase):
    def test_packed_weights_replace_both_bf16_copies(self):
        from model import Mixer

        weights = Mock()
        weights.cuda.return_value = torch.ones(8, dtype=torch.bfloat16)
        weights.linear.side_effect = [torch.ones(6, 8), torch.ones(8, 2)]
        cfg = SimpleNamespace(hidden_size=2, hc_count=4, rms_norm_eps=1e-6)
        api = SimpleNamespace(fp32_gates=True, pad_hc=True, fp8_hc=True)
        packed = SimpleNamespace(w=torch.zeros(16, 8, dtype=torch.uint8),
                                 u=torch.ones(8, 2, dtype=torch.uint8))
        with patch.dict("sys.modules", gate_math=SimpleNamespace(QuantizedHC=Mock(return_value=packed))):
            layer = Mixer(weights, "", cfg, api)
        self.assertIs(layer.up, packed.u)
        self.assertIs(layer.padded, packed.w)
        self.assertEqual(len(layer.down), 6)
        self.assertEqual(layer.down.data_ptr(), packed.w.data_ptr())


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0)
                     and importlib.util.find_spec("mjolnir"), "requires Qwen4Exp on Thor")
class HCStep(unittest.TestCase):
    def test_up_projection_fuses_four_streams_after_bf16_rounding(self):
        from gate_math import QuantizedHC
        from hc_step import project_streams, reduce_streams

        torch.manual_seed(4307)
        def rand(*shape):
            return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")
        gain = rand(4, 2048)
        proj = QuantizedHC(rand(272, 8192), rand(8192, 256) * 0.02)
        for n in (512, 528, 3968, 4096):
            low = rand(n, 260)[:, :256]
            low[:4].zero_()
            low[4].mul_(128)
            low[5].mul_(1e-4)
            inv = torch.rand(n, 4, device=low.device)
            dense = rand(n, 4, 2048)
            gate = proj.up(low)
            for x in (dense, dense[:, :1].expand_as(dense)):
                ref = reduce_streams(x, gain, inv, gate)
                out = project_streams(x, gain, inv, low, proj)
                self.assertTrue(torch.equal(out, ref), (n, x.stride(), (out != ref).sum().item()))

    def test_intermediate_rounding(self):
        from gate_math import combine, mix, stream_rms
        from hc_step import prepare, reduce_streams
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8

        torch.manual_seed(1973)
        def rand(*shape):
            return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")
        gain = rand(4, 2048)
        for n in (512, 1024, 3968, 4096):
            x = rand(n, 4, 2048)
            x[:4].zero_()
            x[5] *= 1e-8
            x[6] *= 1e3
            block = rand(n, 2048)
            block[:4].zero_()
            scale = torch.rand(n, 4, 1, device=x.device) * 2
            gate = rand(n, 8192)
            for carry in (False, True):
                with self.subTest(n=n, carry=carry):
                    base = x if carry else x[:, :1].expand_as(x)
                    ref = combine(base, block, scale) if carry else base
                    rms = stream_rms(ref.contiguous(), gain, 1e-6)
                    packed, scales = per_token_group_quant_fp8(
                        rms.flatten(1), 128, column_major_scales=True, use_ue8m0=False)
                    args = (block, scale) if carry else (None, None)
                    result, norm, q, s = prepare(base, gain, 1e-6, *args)
                    self.assertTrue(torch.equal(result, ref))
                    self.assertTrue(torch.equal(s, scales), (s != scales).sum().item())
                    self.assertTrue(torch.equal(q.view(torch.uint8), packed.view(torch.uint8)))
                    self.assertTrue(torch.equal(reduce_streams(result, gain, norm, gate), mix(rms, gate)))
