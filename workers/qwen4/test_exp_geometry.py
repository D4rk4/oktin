"""Compatibility checks for Qwen4-MoE layouts. No checkpoint is required."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from weights import config


def spec():
    return dict(model_type="qwen4_exp_text", hidden_size=2560, hc_count=4,
                hc_lowrank=320, num_hidden_layers=48, num_experts=512,
                num_experts_per_tok=10, moe_intermediate_size=640,
                max_position_embeddings=262144, num_attention_heads=24,
                num_key_value_heads=2, head_dim=256, hidden_act="silu",
                linear_num_key_heads=16, linear_num_value_heads=48,
                linear_key_head_dim=128, linear_value_head_dim=128,
                indexer_budget=2048, indexer_compress_ratio=4, indexer_kv_heads=1,
                layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 12)


class Geometry(unittest.TestCase):
    def test_sparse_alias_and_mlp_schedule(self):
        types = ["linear_attention"] * 3 + ["qwen_sparse_attention"]
        c = self.read(num_hidden_layers=4, layer_types=types, decoder_sparse_step=2,
                      mlp_only_layers=[1], intermediate_size=1024)
        self.assertEqual(c.moe_layers, (False, False, False, True))
        self.assertTrue(all(self.read().moe_layers))
        for bad in (dict(decoder_sparse_step=0), dict(mlp_only_layers=[48], intermediate_size=32),
                    dict(mlp_only_layers=[-1]), dict(mlp_only_layers=[0]),
                    dict(shared_expert_intermediate_size=-1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.read(**bad)

    def test_dense_and_routed_layers(self):
        from model import Layer
        cfg = self.read(num_hidden_layers=2, layer_types=["linear_attention", "qwen_sparse_attention"],
                        mlp_only_layers=[0], intermediate_size=6, hidden_size=16, ple_layer_ids=[])
        x = torch.linspace(-1., 1., 48).view(3, 16)
        gate, up = torch.linspace(-.2, .2, 192).view(2, 6, 16)
        down = torch.eye(16, 6)
        weights = Mock()
        weights.linear.side_effect = [torch.cat((gate, up)), down]
        api = SimpleNamespace(fp32_gates=True)
        with (patch("model.Mixer"), patch("model.Delta"), patch("model.Attention") as qsa,
              patch("model.MoE") as routed):
            dense = Layer(weights, cfg, 0, api, None)
            sparse = Layer(weights, cfg, 1, api, None)
        qsa.assert_called_once_with(weights, "layers.1.self_attn.", cfg, None, api)
        routed.assert_called_once_with(weights, "layers.1.mlp.", cfg, api)
        self.assertIs(sparse.mlp, routed.return_value)
        self.assertEqual(weights.linear.call_args_list[0].args, ("layers.0.mlp.", "gate_proj", "up_proj"))
        ref = (torch.nn.functional.silu(x @ gate.T) * (x @ up.T)) @ down.T
        torch.testing.assert_close(dense.mlp(x), ref)

    def test_no_shared_expert_keeps_all_router_logits(self):
        from model import MoE
        cfg = SimpleNamespace(num_experts=3, num_experts_per_tok=2, shared_expert_intermediate_size=0,
                              side_fp8=True)
        weights = Mock()
        weights.linear.return_value = torch.eye(3)
        x = torch.tensor([[1., 0., 2.], [2., 3., 1.]])
        for split in (True, False):
            routed = Mock(side_effect=lambda inputs, ids, probs: inputs * 2)
            with patch("model.Experts", return_value=routed):
                layer = MoE(weights, "", cfg, SimpleNamespace(moe_tail=False, split_router=split))
            weights.linear.assert_called_once_with("", "gate")
            weights.reset_mock()
            torch.testing.assert_close(layer(x), x * 2)
            _, ids, probs = routed.call_args.args
            self.assertEqual(ids.tolist(), [[2, 0], [1, 0]])
            torch.testing.assert_close(probs, x.gather(1, ids).softmax(-1))

    @patch.dict(os.environ, {"OKTIN_Q4_SIDE_FP8": "1"}, clear=True)
    def test_side_policy_follows_weights_not_head_count(self):
        opts = dict(quant_method="modelopt", quant_algo="MIXED_PRECISION")
        for kind in ("qwen4_exp_text", "qwen4_moe_text"):
            self.assertTrue(self.read(model_type=kind, quantization_config=opts).side_fp8)
            plain = dict(opts, quant_algo="NVFP4")
            self.assertFalse(self.read(model_type=kind, quantization_config=plain).side_fp8)
        self.assertFalse(self.read().side_fp8)
        for proj in ("linear_attn.in_proj_z", "self_attn.q_proj",
                     "self_attn.indexer.index_qk_proj", "mlp.shared_expert.down_proj"):
            opts["quantized_layers"] = {"model.layers.0." + proj: {}}
            self.assertFalse(self.read(quantization_config=opts).side_fp8)
        opts["quantized_layers"] = {"mtp.layers.0.self_attn.k_proj": {},
                                    "layers.0.mlp.experts.1.gate_proj": {}}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "config.json").write_text(json.dumps({"text_config": spec(), "quantization_config": opts}))
            self.assertTrue(config(path, 1024).side_fp8)
            os.environ["OKTIN_Q4_SIDE_FP8"] = "0"
            self.assertFalse(config(path, 1024).side_fp8)

    def read(self, **args):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "config.json").write_text(json.dumps({"text_config": {**spec(), **args}}))
            return config(path, 133120)

    def test_exp(self):
        c = self.read()
        self.assertEqual((c.num_experts, c.num_experts_per_tok, c.linear_num_value_heads), (512, 10, 48))
        self.assertEqual(c.num_attention_heads // c.num_key_value_heads, 12)

    def test_other_shapes(self):
        c = self.read(num_experts=128, num_experts_per_tok=6, num_attention_heads=32,
                      num_key_value_heads=4, linear_num_key_heads=8, linear_num_value_heads=24)
        self.assertEqual(c.num_experts_per_tok, 6)

    def test_bad_geometry(self):
        for bad in (dict(num_key_value_heads=0), dict(num_key_value_heads=5),
                    dict(linear_num_key_heads=0), dict(linear_num_value_heads=47),
                    dict(num_experts_per_tok=33), dict(model_type="other")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.read(**bad)

    def test_shard_lookup(self):
        from ple_rows import MappedRows
        data = torch.arange(80, dtype=torch.uint8).view(20, 4)
        table = MappedRows(list(data.split([3, 10, 2, 5])))
        for idx in ([], [0], [3, 19, 3, 12, 2, 15, 13, 0, 14], list(range(20)) * 129):
            ids = torch.tensor(idx, dtype=torch.long)
            self.assertTrue(torch.equal(table.index_select(0, ids), data.index_select(0, ids)))
        for i in (-1, 20):
            with self.assertRaises(IndexError):
                table.index_select(0, torch.tensor([i]))

    def test_checkpoint_advice(self):
        import mmap
        from unittest.mock import patch
        from ple_rows import MappedRows

        data = torch.arange(64, dtype=torch.uint8).view(16, 4)
        parts = [data[1:8], data[8:]]
        with patch("ctypes.CDLL") as libc:
            fn = libc.return_value.madvise
            fn.return_value = -1  # Even refused advice must preserve lookup.
            with patch.object(mmap, "MADV_RANDOM", 1, create=True):
                table = MappedRows.from_checkpoint(parts)
            self.assertEqual(len(fn.call_args_list), 2)
            for block, call in zip(parts, fn.call_args_list):
                start, size, mode = call.args
                self.assertEqual(start % mmap.PAGESIZE, 0)
                self.assertLessEqual(start, block.data_ptr())
                self.assertLess(block.data_ptr() - start, mmap.PAGESIZE)
                self.assertEqual(start + size, block.data_ptr() + block.numel())
                self.assertEqual(mode, 1)
            ids = torch.tensor([14, 0, 7, 7, 1])
            self.assertTrue(torch.equal(table.index_select(0, ids), data[1:][ids]))
            fn.reset_mock()
            MappedRows(parts)
            fn.assert_not_called()
            with patch.object(mmap, "MADV_RANDOM", None, create=True):
                self.assertTrue(torch.equal(MappedRows.from_checkpoint(parts).index_select(0, ids), data[1:][ids]))
            fn.assert_not_called()

    def test_untrusted_template(self):
        from codec import TemplateCodec
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "chat_template.jinja").write_text("wrong")
            with self.assertRaisesRegex(ValueError, "digest"):
                TemplateCodec(path, "0" * 64, 123)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_exact_router_ids(self):
        from gate_math import route
        torch.manual_seed(15)
        for n, k in ((256, 8), (512, 10), (111, 6), (7, 7), (128, 1)):
            scores = torch.randn(97, n + 4, dtype=torch.bfloat16, device="cuda")[:, :n]
            scores[0].zero_()
            scores[1, -k:] = 10
            expected = scores.argsort(stable=True, descending=True)[:, :k]
            for renorm in (False, True):
                ref = scores.float().softmax(-1).gather(1, expected)
                if renorm:
                    ref = ref / ref.sum(-1, keepdim=True)
                actual, ids = route(scores, renorm, k)
                self.assertTrue(torch.equal(ids.long(), expected))
                torch.testing.assert_close(actual, ref, rtol=2e-6, atol=1e-7)
