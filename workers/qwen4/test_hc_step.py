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

    def test_bulk_uses_generic_mixer_when_fp8_layout_is_unsupported(self):
        from model import Mixer

        cfg = SimpleNamespace(hidden_size=80, hc_count=3, rms_norm_eps=1e-6)
        weights = Mock()
        weights.cuda.return_value = torch.ones(240, dtype=torch.bfloat16)
        weights.linear.side_effect = [torch.randn(13, 240).bfloat16(), torch.randn(240, 10).bfloat16()]
        api = SimpleNamespace(hc_step=True, fp32_gates=True, pad_hc=True, fp8_hc=True, fixed_hc=False,
                              thor=False)
        quant = Mock()
        quant.supports.return_value = False
        with patch.dict("sys.modules", gate_math=SimpleNamespace(QuantizedHC=quant)):
            layer = Mixer(weights, "", cfg, api)
        quant.assert_not_called()
        x = torch.randn(19, 3, 80).bfloat16()
        block = torch.randn(19, 80).bfloat16()
        scale = torch.rand(19, 3, 1)
        for args in ((), (block, scale)):
            base = layer.combine(x, *args) if args else x
            mix, inject = layer(base)
            result = layer.bulk(x, *args)
            for out, ref in zip(result, (base, mix, inject), strict=True):
                self.assertTrue(torch.equal(out, ref))


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires Triton imports")
class HCGeometry(unittest.TestCase):
    def test_fp8_alignment(self):
        from gate_math import QuantizedHC

        def supported(streams, width, rank, rows):
            down = torch.empty(rows, streams * width, dtype=torch.bfloat16, device="meta")
            up = torch.empty(streams * width, rank, dtype=down.dtype, device=down.device)
            return QuantizedHC.supports(down, up, streams)

        for count, width, rank in ((4, 2048, 256), (4, 2560, 320), (3, 1536, 192)):
            with self.subTest(streams=count, width=width):
                self.assertTrue(supported(count, width, rank, rank))
                self.assertTrue(supported(count, width, rank, rank + 16))
                self.assertFalse(supported(count, width, rank, rank + count))
                self.assertFalse(supported(count, width, rank, rank + 32))
        self.assertFalse(supported(4, 2080, 256, 272))  # A group would cross stream boundaries.
        self.assertFalse(supported(4, 2560, 304, 320))  # Partial MX group.
        self.assertFalse(supported(0, 2560, 320, 336))

    def test_layout_guards_before_kernel_launch(self):
        from gate_math import activate, mix
        from hc_step import prepare, reduce_streams

        def data(*shape):
            return torch.empty(*shape, dtype=torch.bfloat16, device="meta")

        x, gain = data(512, 3, 384), data(3, 384)
        inv = data(512, 3).float()
        with self.assertRaises(ValueError):
            prepare(data(512, 3, 400), data(3, 400), 1e-6, None, None)
        with self.assertRaises(ValueError):
            prepare(x, gain, 1e-6, data(512, 384), None)
        with self.assertRaises(ValueError):
            prepare(x, gain, 1e-6, None, inv.unsqueeze(-1))
        with self.assertRaises(ValueError):
            prepare(x, gain, 1e-6, data(512, 384), data(512, 4, 1).float())
        with self.assertRaises(ValueError):
            activate(data(512, 3), 3)
        with self.assertRaises(ValueError):
            mix(x, data(512, 384))
        with self.assertRaises(ValueError):
            reduce_streams(x, gain, inv[:, :2], data(512, 3 * 384))
        with self.assertRaises(ValueError):
            reduce_streams(x, gain, inv, data(512, 3 * 384 + 1)[:, :-1])


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0)
                     and importlib.util.find_spec("mjolnir"), "requires Qwen4Exp on Thor")
class HCStep(unittest.TestCase):
    @staticmethod
    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    def test_rank_320_decode_and_verification(self):
        from gate_math import QuantizedHC

        torch.manual_seed(2451)
        up = self.rand(10240, 320)
        for rows in (320, 336):
            down = self.rand(rows, 10240)
            pair = QuantizedHC(down, up)
            for op, weight in ((pair.down, down), (pair.up, up)):
                x = self.rand(8, weight.size(1))
                anchor = op(x[:1])
                for n in range(1, 9):
                    with self.subTest(op=op.__name__, n=n, rows=rows):
                        out = op(x[:n])
                        ref = torch.nn.functional.linear(x[:n], weight)
                        self.assertEqual(out.shape, ref.shape)
                        self.assertEqual(out.dtype, ref.dtype)
                        self.assertTrue(torch.equal(out[:1], anchor))
                        error = (out.float() - ref.float()).norm() / ref.float().norm()
                        self.assertLess(float(error), .065)

    def test_activation_ignores_padding(self):
        from gate_math import activate

        torch.manual_seed(516)
        for streams, rank in ((4, 256), (4, 320), (3, 192)):
            with self.subTest(streams=streams, rank=rank):
                raw = self.rand(17, rank + 16)
                raw[:, rank + streams:] = float("nan")
                logical = raw[:, :rank + streams]
                low, scale = activate(logical, streams)
                z, inj = (logical.float() / streams).split((rank, streams), dim=1)
                self.assertTrue(torch.equal(low, torch.nn.functional.silu(z).bfloat16()))
                self.assertEqual(scale.dtype, torch.float32)
                torch.testing.assert_close(scale, 2 * inj.sigmoid().unsqueeze(-1), rtol=2e-6, atol=1e-7)

    def test_up_projection_fuses_four_streams_after_bf16_rounding(self):
        from gate_math import QuantizedHC
        from hc_step import project_streams, reduce_streams

        torch.manual_seed(4307)
        for width, rank in ((2048, 256), (2560, 320)):
            gain = self.rand(4, width)
            proj = QuantizedHC(self.rand(rank + 16, 4 * width), self.rand(4 * width, rank) * 0.02)
            for n in (512, 528, 3968, 4096):
                low = self.rand(n, rank + 4)[:, :rank]
                low[:4].zero_()
                low[4].mul_(128)
                low[5].mul_(1e-4)
                inv = torch.rand(n, 4, device=low.device)
                dense = self.rand(n, 4, width)
                gate = proj.up(low)
                for x in (dense, dense[:, :1].expand_as(dense)):
                    with self.subTest(width=width, n=n, stride=x.stride()):
                        ref = reduce_streams(x, gain, inv, gate)
                        with patch.object(proj, "up", wraps=proj.up) as up:
                            out = project_streams(x, gain, inv, low, proj)
                        self.assertEqual(up.called, n % 128 != 0)
                        self.assertTrue(torch.equal(out, ref), (out != ref).sum().item())

    def test_intermediate_rounding(self):
        from gate_math import combine, mix, stream_rms
        from hc_step import prepare, reduce_streams
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8

        torch.manual_seed(1973)
        for streams, width in ((4, 2048), (4, 2560), (3, 384)):
            gain = self.rand(streams, width)
            for n in (512, 1024, 3968, 4096):
                x = self.rand(n, streams, width)
                x[:4].zero_()
                x[5] *= 1e-8
                x[6] *= 1e3
                block = self.rand(n, width)
                block[:4].zero_()
                scale = torch.rand(n, streams, 1, device=x.device) * 2
                gate = self.rand(n, streams * width)
                for carry in (False, True):
                    with self.subTest(n=n, streams=streams, width=width, carry=carry):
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
