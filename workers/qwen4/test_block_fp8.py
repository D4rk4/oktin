"""Verify independent target-only block scaling and the actual Thor kernels."""
import importlib.util
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from attention import Attention, Delta
from model import MoE
from projections import BlockFP8, output_projection
from weights import block_fp8_modes, native


class BlockModes(unittest.TestCase):
    @patch.dict(os.environ, {"OKTIN_Q4_SIDE_FP8": "1"}, clear=True)
    def test_side_modes(self):
        with self.assertRaisesRegex(ValueError, "Thor"):
            block_fp8_modes(False)
        for opt in ("FP8_SHARED", "FP8_GDN_OUT", "BLOCK_QKVZ", "FP8_QKVZ", "FP8_OUT"):
            with patch.dict(os.environ, {"OKTIN_Q4_" + opt: "1"}), self.assertRaisesRegex(ValueError, "SIDE_FP8"):
                block_fp8_modes(True)
        os.environ.update(OKTIN_Q4_SIDE_FP8="0", OKTIN_Q4_BLOCK_QKVZ="1", OKTIN_Q4_FP8_QKVZ="1")
        with self.assertRaisesRegex(ValueError, "QKVZ"):
            block_fp8_modes(True)

    def test_target_qkvz_uses_one_scale_scheme_and_separate_bf16_ab(self):
        cfg = SimpleNamespace(linear_num_key_heads=1, linear_num_value_heads=1, side_fp8=True,
                              linear_key_head_dim=2, linear_value_head_dim=2,
                              hidden_size=4, output_gate_type="sigmoid", rms_norm_eps=1e-6)
        api = SimpleNamespace(bulk=False, thor=False)
        qkvz = torch.arange(32.).view(8, 4)
        ab = torch.tensor([[2., 1., 0., 0.], [0., 0., 1., 1.]])
        out = torch.ones(4, 2)
        weights = Mock()
        weights.linear.side_effect = [qkvz, ab, out]
        weights.cuda.side_effect = [torch.ones(6, 1, 4), torch.zeros(1), torch.zeros(1), torch.ones(2)]
        state = torch.zeros(1, 2, 2)
        packed = Mock(side_effect=lambda x: F.linear(x, qkvz))
        with (patch("attention.torch.zeros", return_value=state),
              patch("attention.BlockFP8", side_effect=[packed, object()]) as block):
            layer = Delta(weights, "gdn.", cfg, api)
        self.assertIs(block.call_args_list[0].args[0], qkvz)
        self.assertIs(block.call_args_list[1].args[0], out)
        self.assertIs(layer.inp, ab)
        for n in (1, 8, 103, 128, 4096):
            x = torch.ones(n, 4)
            got = torch.cat(layer._inputs(x), -1)
            self.assertTrue(torch.equal(got, F.linear(x, torch.cat([qkvz, ab]))))
        self.assertEqual(packed.call_count, 5)

    def test_qsa_packs_indexer_with_qkv(self):
        cfg = SimpleNamespace(num_attention_heads=2, num_key_value_heads=1, head_dim=2,
                              indexer_compress_ratio=4, indexer_budget=8, indexer_n_heads=1,
                              indexer_head_dim=2, context=16, side_fp8=True)
        weights = Mock()
        inp, out = torch.arange(64.).view(16, 4), torch.eye(4)
        weights.linear.side_effect = [inp, out]
        weights.cuda.return_value = torch.ones(2)
        with patch("attention.BlockFP8", side_effect=[lambda x: F.linear(x, inp), object()]) as block:
            layer = Attention(weights, "qsa.", cfg, None, SimpleNamespace(thor=False, bulk=False))
        self.assertIs(block.call_args_list[0].args[0], inp)
        self.assertIs(block.call_args_list[1].args[0], out)
        self.assertIsNone(layer.inp)
        self.assertIsNone(layer.proj)
        x = torch.ones(3, 4)
        for indexed in (True, False):
            parts = layer.parts if indexed else layer.parts[:3]
            self.assertTrue(torch.equal(torch.cat(layer._inputs(x, indexed), -1), F.linear(x, inp[:sum(parts)])))

    def test_prefill_flags_do_not_quantize_gdn(self):
        opts = dict(OKTIN_Q4_PREFILL_IO="1", OKTIN_PREFILL_CHUNK="4096",
                    OKTIN_Q4_FP32_GATES="1", OKTIN_Q4_FAST_QSA="1")
        with (patch.dict(os.environ, opts, clear=True),
              patch("weights.C.CDLL", return_value=Mock()),
              patch("torch.cuda.get_device_capability", return_value=(11, 0))):
            api = native("stub")
            self.assertTrue(api.prefill_io)
            self.assertFalse(api.fp8_gdn_out)
            self.assertFalse(api.short_qsa)
            os.environ["OKTIN_Q4_SHORT_QSA"] = "1"
            self.assertTrue(native("stub").short_qsa)
            os.environ["OKTIN_Q4_FP32_GATES"] = "0"
            with self.assertRaisesRegex(ValueError, "FP32 gates"):
                native("stub")

    def test_prefill_io_preserves_bf16_gdn(self):
        # Qualify for every shape check of the fused FP8-only path.
        layer = Delta.__new__(Delta)
        layer.api = SimpleNamespace(verify_io=True, prefill_io=True, thor=False)
        layer.fp8_out = None
        layer.gate = torch.sigmoid
        layer.gain = torch.ones(128)
        layer.eps = 1e-6
        layer.proj = torch.eye(4, dtype=torch.bfloat16)
        for n in (1, 8, 512, 4096):
            x = Mock(is_cuda=True)
            x.size.side_effect = {1: 48, 2: 128}.__getitem__
            x.is_contiguous.return_value = True
            x.__len__ = Mock(return_value=n)
            z = Mock()
            z.stride.return_value = 1
            gated = torch.ones(n, 4, dtype=torch.bfloat16)
            layer._gated = Mock(return_value=gated)
            self.assertTrue(torch.equal(layer._output(x, z), gated))
            layer._gated.assert_called_once_with(x, z)

    def test_independent_switches_and_legacy_conflict(self):
        for shared in (0, 1):
            for gdn in (0, 1):
                env = dict(OKTIN_Q4_FP8_SHARED=str(shared), OKTIN_Q4_FP8_GDN_OUT=str(gdn))
                with patch.dict(os.environ, env, clear=True):
                    self.assertEqual(block_fp8_modes(True), (bool(shared), bool(gdn)))
                    if shared or gdn:
                        with self.assertRaisesRegex(ValueError, "Thor"):
                            block_fp8_modes(False)
                    else:
                        self.assertEqual(block_fp8_modes(False), (False, False))
                    os.environ["OKTIN_Q4_FP8_OUT"] = "1"
                    if gdn:
                        with self.assertRaisesRegex(ValueError, "FP8_OUT"):
                            block_fp8_modes(True)
                    else:
                        self.assertEqual(block_fp8_modes(True), (bool(shared), False))

    def test_only_shared_matmuls_of_target(self):
        api = SimpleNamespace(moe_tail=False, fp8_shared=True, split_router=True)
        cfg = SimpleNamespace(num_experts_per_tok=1)
        router = torch.tensor([[2., 0.], [1., 0.], [-1., 0.]])
        up, down = torch.eye(2).repeat(2, 1), torch.eye(2)
        x = torch.tensor([[1., 2.]])
        routed = Mock(side_effect=lambda rows, ids, probs: rows)
        weights = Mock()
        weights.linear.side_effect = [router, up, down] * 3
        with patch("model.Experts", return_value=routed), patch.object(
                BlockFP8, "__init__", return_value=None) as pack, patch.object(
                BlockFP8, "__call__", side_effect=[torch.cat([x, x], -1), x * 3]) as mm:
            layer = MoE(weights, "", cfg, api)
            draft = MoE(weights, "", cfg, api, experts=routed)
            default = MoE(weights, "", cfg, SimpleNamespace(moe_tail=False))
            self.assertIs(default.up, up)
            self.assertIs(default.down, down)
            self.assertEqual(pack.call_count, 2)
            self.assertIs(pack.call_args_list[0].args[0], up)
            self.assertIs(pack.call_args_list[1].args[0], down)
            self.assertIs(layer.router, router)
            gate = torch.sigmoid(-x[:, :1])
            torch.testing.assert_close(layer(x), x + gate * (x * 3))
            self.assertEqual(routed.call_args.args[1].item(), 0)
            torch.testing.assert_close(mm.call_args_list[1].args[0], F.silu(x) * x)
            torch.testing.assert_close(draft(x), x + gate * (F.silu(x) * x))
            self.assertEqual(mm.call_count, 2)

    def test_output_dispatch_for_all_widths(self):
        packed = object.__new__(BlockFP8)
        with patch.object(BlockFP8, "__call__", side_effect=lambda x: x) as mm:
            for n in (1, 8, 95, 512, 4096):
                x = torch.zeros(n, 2)
                self.assertIs(output_projection(None, x, None, packed), x)
            self.assertEqual(mm.call_count, 5)

    def test_gdn_packs_only_output(self):
        cfg = SimpleNamespace(linear_num_key_heads=1, linear_num_value_heads=1,
                              linear_key_head_dim=2, linear_value_head_dim=2,
                              hidden_size=4, output_gate_type="sigmoid", rms_norm_eps=1e-6)
        api = SimpleNamespace(bulk=False, thor=False, fp8_gdn_out=True)
        inp, out = torch.ones(10, 4), torch.ones(4, 2)
        weights = Mock()
        weights.linear.side_effect = [inp, out] * 2
        weights.cuda.side_effect = [torch.ones(6, 1, 4), torch.zeros(1), torch.zeros(1), torch.ones(2)] * 2
        state = torch.zeros(1, 2, 2)
        with (patch("attention.torch.zeros", return_value=state), patch("attention.BlockFP8") as block,
              patch.dict(os.environ, OKTIN_Q4_FP8_OUT="0")):
            layer = Delta(weights, "gdn.", cfg, api)
            del api.fp8_gdn_out
            default = Delta(weights, "gdn.", cfg, api)
        self.assertIs(default.proj, out)
        self.assertIsNone(default.fp8_out)
        block.assert_called_once_with(out)
        self.assertIs(layer.inp, inp)
        self.assertIsNone(layer.fp8_in)
        self.assertIsNone(layer.proj)
        self.assertIs(layer.fp8_out, block.return_value)

    def test_pack_once_and_quantize_each_input(self):
        w, s = torch.empty(256, 128), torch.empty(2, 1)
        cast = Mock(return_value=(w, s))
        q, a = torch.empty(3, 128), torch.empty(3, 1)
        quant = Mock(return_value=(q, a))
        mm = Mock()
        modules = {
            "vllm._custom_ops": SimpleNamespace(cutlass_scaled_mm=mm),
            "vllm.model_executor.layers.quantization.utils.fp8_utils":
                SimpleNamespace(per_token_group_quant_fp8=quant),
            "vllm.utils.deep_gemm": SimpleNamespace(per_block_cast_to_fp8=cast),
        }
        source = w.bfloat16()
        with patch.dict(sys.modules, modules):
            packed = BlockFP8(source)
        x = torch.empty(3, 128, dtype=torch.bfloat16)
        for _ in range(2):
            self.assertIs(packed(x), mm.return_value)
        cast.assert_called_once_with(source, block_size=[128, 128], use_ue8m0=False)
        self.assertEqual(quant.call_count, 2)
        quant.assert_called_with(x, 128, column_major_scales=True, use_ue8m0=False)
        mm.assert_called_with(q, packed.weight, scale_a=a, scale_b=packed.scales, out_dtype=x.dtype)
        self.assertEqual(packed.weight.stride(), w.T.stride())
        self.assertEqual(packed.scales.shape, s.T.shape)
        for bad in (x.float(), x[:, :-1], x[None]):
            with self.assertRaises(ValueError):
                packed(bad)

    @patch.dict(sys.modules, {"vllm._custom_ops": None})
    def test_reject_unsupported_weights(self):
        for w in (torch.zeros(128, 128), torch.zeros(129, 128, dtype=torch.bfloat16),
                  torch.zeros(128, 129, dtype=torch.bfloat16),
                  torch.zeros(128, 128, 1, dtype=torch.bfloat16)):
            with self.assertRaises(ValueError):
                BlockFP8(w)


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0)
                     and importlib.util.find_spec("vllm"), "requires vLLM on Thor")
class BlockGPU(unittest.TestCase):
    def test_cutlass_shapes_and_graph(self):
        from vllm._custom_ops import cutlass_scaled_mm
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
        from vllm.utils.deep_gemm import per_block_cast_to_fp8

        torch.manual_seed(110)
        for out, inner in ((1024, 2048), (2048, 512), (2048, 4096)):
            weight = torch.randn(out, inner, device="cuda", dtype=torch.bfloat16)
            weight[:128, :128] *= .03125
            packed = BlockFP8(weight)
            w, ws = per_block_cast_to_fp8(weight, block_size=[128, 128], use_ue8m0=False)
            x = torch.randn(4096, inner + 8, device="cuda", dtype=weight.dtype)[:, :inner]
            x[1, :128] = 0
            x[2] *= 32
            anchor = packed(x[:1])
            for n in (*range(1, 9), 95, 103, 105, 108, 4096):
                with self.subTest(out=out, inner=inner, n=n):
                    q, s = per_token_group_quant_fp8(x[:n].contiguous(), 128,
                                                    column_major_scales=True, use_ue8m0=False)
                    ref = cutlass_scaled_mm(q, w.T, scale_a=s, scale_b=ws.T, out_dtype=x.dtype)
                    got = packed(x[:n])
                    self.assertEqual(got.dtype, x.dtype)
                    self.assertTrue(torch.equal(got, ref))
                    if n <= 8:
                        self.assertTrue(torch.equal(got[:1], anchor))
                    bf = F.linear(x[:n], weight).float()
                    self.assertLess(float((got.float() - bf).norm() / bf.norm()), .065)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = packed(x[:8])
            x[:8].copy_(x[8:16])
            graph.replay()
            self.assertTrue(torch.equal(captured, packed(x[:8])))
