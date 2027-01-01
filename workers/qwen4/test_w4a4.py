"""CPU checks for W4A4, plus a Thor regression with CK and OKTIN_NATIVE."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from weights import Experts, native


class ModeTest(unittest.TestCase):
    def load(self, mode, capability=(11, 0)):
        with (patch.dict(os.environ, {"OKTIN_CUDA_NVFP4_MOE": mode, "OKTIN_PREFILL_CHUNK": "128",
                                     "OKTIN_Q4_INDEXED_FP32_HEAD": "0"}),
              patch("weights.C.CDLL", return_value=Mock()),
              patch("torch.cuda.get_device_capability", return_value=capability)):
            return native("stub")

    def test_explicit_mode(self):
        for mode in ("w4a32", "w4a16", "w4a4"):
            api = self.load(mode)
            self.assertIs(api.tiled, mode == "w4a16")
            self.assertIs(api.w4a4, mode == "w4a4")
        with self.assertRaisesRegex(ValueError, "OKTIN_CUDA_NVFP4_MOE"):
            self.load("auto")
        with self.assertRaisesRegex(RuntimeError, "Thor"):
            self.load("w4a4", (10, 0))

    def test_thor_math_and_sparse_opt_ins(self):
        with patch.dict(os.environ, OKTIN_Q4_FIXED_HC="1", OKTIN_Q4_FUSED_TOPK="1",
                        OKTIN_Q4_FUSED_QSA="1", OKTIN_Q4_VERIFY_QSA="1"):
            api = self.load("w4a32")
            self.assertTrue(api.fixed_hc)
            self.assertIsNone(api.fused_qsa)
            self.assertIsNone(api.verify_qsa)
            self.assertIsNone(api.fused_topk)
            self.assertFalse(self.load("w4a32", (10, 0)).fixed_hc)

    def test_invalid_nvfp4_geometry_fails_before_weight_load(self):
        cfg = SimpleNamespace(num_experts=256, hidden_size=2048, moe_intermediate_size=512,
                              num_experts_per_tok=8)
        for requested in ("w4a32", "w4a16", "w4a4"):
            api = self.load(requested)
            for field, value in (("num_experts", 7), ("num_experts", 4097), ("hidden_size", 0),
                                 ("hidden_size", 32784), ("moe_intermediate_size", 641),
                                 ("num_experts_per_tok", 0), ("num_experts_per_tok", 33)):
                with (self.subTest(requested=requested, field=field, value=value),
                      patch("torch.empty", side_effect=AssertionError("allocated invalid shape")),
                      self.assertRaises(ValueError)):
                    Experts(None, "", SimpleNamespace(**{**vars(cfg), field: value}), api)

    def test_moe_dispatch_by_geometry(self):
        from weights import expert_mode
        for n, h, m, k, w4a4, w4a16 in (
                (256, 2048, 512, 8, "w4a4", "w4a16"),
                (512, 2560, 640, 10, "w4a4", "w4a32"),
                (512, 2048, 512, 8, "w4a4", "w4a16"),
                (128, 2048, 512, 1, "w4a4", "w4a32"),
                (64, 3072, 1024, 4, "w4a4", "w4a32"),
                (32, 1536, 704, 6, "w4a4", "w4a32"),
                (256, 2112, 512, 8, "w4a32", "w4a32"),
                (256, 2048, 544, 8, "w4a32", "w4a32")):
            cfg = SimpleNamespace(num_experts=n, hidden_size=h, moe_intermediate_size=m,
                                  num_experts_per_tok=k)
            for requested, expected in (("w4a32", "w4a32"), ("w4a4", w4a4), ("w4a16", w4a16)):
                with self.subTest(requested=requested, cfg=cfg):
                    self.assertEqual(expert_mode(cfg, self.load(requested)), expected)

    def test_bad_w4a4_tiles_fail_before_allocation(self):
        from w4a4 import W4A4
        for h, m in ((192, 128), (256, 96)):
            with (self.subTest(h=h, m=m), patch("torch.empty", side_effect=AssertionError("allocated invalid shape")),
                  self.assertRaisesRegex(ValueError, "W4A4")):
                W4A4(2, h, m, 2)


def checkpoint(cfg):
    tensors = {}
    h, m = cfg.hidden_size, cfg.moe_intermediate_size
    for i in range(cfg.num_experts):
        for projection in ("gate", "up", "down"):
            rows, cols = (h, m) if projection == "down" else (m, h)
            name = f"experts.{i}.{projection}_proj."
            tensors[name + "weight"] = torch.arange(rows * cols // 2, dtype=torch.uint8).view(rows, -1)
            tensors[name + "weight_scale"] = torch.zeros(rows, cols // 16, dtype=torch.float8_e4m3fn)
            tensors[name + "weight_scale_2"] = torch.ones(1)
            tensors[name + "input_scale"] = torch.ones(1)
    return tensors


class ExpertTest(unittest.TestCase):
    def test_fallback_uploads_and_runs_row_major_table(self):
        cfg = SimpleNamespace(num_experts=3, hidden_size=144, moe_intermediate_size=80,
                              num_experts_per_tok=2)
        tensors = checkpoint(cfg)
        for mode in ("w4a4", "w4a16"):
            api = SimpleNamespace(w4a4=mode == "w4a4", tiled=mode == "w4a16", prefill=True,
                                  oktin_q4_table=lambda *args: 1, oktin_q4_drop=lambda table: None,
                                  oktin_q4_moe=lambda *args: 0)
            with (self.subTest(mode=mode), patch.object(torch.Tensor, "cuda", lambda t: t),
                  patch("torch.cuda.current_stream", return_value=SimpleNamespace(cuda_stream=0))):
                layer = Experts(SimpleNamespace(get=tensors.__getitem__), "", cfg, api)
                self.assertEqual(layer.mode, "w4a32")
                self.assertFalse(layer.prefill)
                self.assertTrue(torch.equal(layer.weights[1, 2], tensors["experts.1.down_proj.weight"].flatten()))
                x = torch.zeros(1, 144, dtype=torch.bfloat16)
                ids = torch.tensor([[2, 0]])
                self.assertEqual(layer(x, ids, torch.full((1, 2), 0.5)).shape, x.shape)
                with self.assertRaisesRegex(ValueError, "shape"):
                    layer(x, ids[:, :1], torch.ones(1, 1))

    def test_only_share_w4a4_runner_for_matching_geometry(self):
        cfg = SimpleNamespace(num_experts=12, hidden_size=128, moe_intermediate_size=64,
                              num_experts_per_tok=10)
        weights = SimpleNamespace(get=checkpoint(cfg).__getitem__)
        api = SimpleNamespace(w4a4=True, tiled=False, prefill=True, w4a4_runner=None)
        fi, fused = Mock(), Mock()
        fi.fp4_quantize.side_effect = lambda x, *a, **kw: (
            torch.zeros(len(x), 64, dtype=torch.uint8), torch.zeros(len(x), 8, dtype=torch.uint8))
        fused.CuteDslMoEWrapper.side_effect = lambda **kw: Mock(get_valid_tactics=lambda: ())
        with (patch.dict("sys.modules", {"flashinfer": fi, "flashinfer.fused_moe": fused}),
              patch.object(torch.Tensor, "cuda", lambda t: t)):
            first = Experts(weights, "", cfg, api)
            second = Experts(weights, "", cfg, api)
            cfg.num_experts_per_tok = 4
            other = Experts(weights, "", cfg, api)
        self.assertIs(first.w4a4.runner, second.w4a4.runner)
        self.assertIsNot(first.w4a4.runner, other.w4a4.runner)
        self.assertEqual(first.w4a4.sf2.shape, (32, 4, 1, 4, 1, 12))
        self.assertEqual(first.w4a4.runner.run.call_count, 8)
        self.assertEqual(other.w4a4.runner.run.call_count, 8)

    def test_bad_checkpoint_is_not_a_geometry_fallback(self):
        cfg = SimpleNamespace(num_experts=2, hidden_size=128, moe_intermediate_size=64,
                              num_experts_per_tok=2)
        api = SimpleNamespace(w4a4=True, tiled=False, prefill=False, w4a4_runner=None)
        tensors = checkpoint(cfg)
        weights = SimpleNamespace(get=tensors.__getitem__)
        tensors["experts.0.gate_proj.input_scale"].zero_()
        with self.assertRaisesRegex(ValueError, "positive"):
            Experts(weights, "", cfg, api)
        cfg.hidden_size = 144
        with self.assertRaisesRegex(ValueError, "projection"):
            Experts(weights, "", cfg, api)


class LayoutTest(unittest.TestCase):
    def setUp(self):
        from w4a4 import W4A4
        torch.manual_seed(3)
        self.moe = W4A4(2, 256, 128, 2)
        self.weights = []
        self.scales = []
        for i in range(2):
            for j in range(3):
                rows, cols = (256, 128) if j == 2 else (128, 256)
                w = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8)
                s = torch.randint(0, 127, (rows, cols // 16), dtype=torch.uint8)
                self.weights.append(w)
                self.scales.append(s)
                g = torch.tensor([1. + i + (2 if j == 2 else 0)])
                a = torch.tensor([.25 * (i + 1) * (4 if j == 2 else 1)])
                self.moe.load(i, j, w, s, g, a)
        self.fi, self.fused = Mock(), Mock()
        self.fused.CuteDslMoEWrapper.return_value.get_valid_tactics.return_value = ()

    def upload(self, runner=None):
        with (patch.dict("sys.modules", {"flashinfer": self.fi, "flashinfer.fused_moe": self.fused}),
              patch.object(torch.Tensor, "cuda", lambda t: t)):
            self.moe.upload(runner)

    def test_share_runner_and_warm_verification_widths_once(self):
        from copy import deepcopy
        other = deepcopy(self.moe)
        self.upload()
        runner = self.moe.runner
        self.fi.fp4_quantize.side_effect = lambda x, *a, **kw: (
            torch.zeros(len(x), 128, dtype=torch.uint8), torch.zeros(len(x), 16, dtype=torch.uint8))
        self.moe.warmup()
        self.moe = other
        self.upload(runner)
        self.assertIs(other.runner, runner)
        self.assertEqual(self.fused.CuteDslMoEWrapper.call_count, 1)
        self.assertEqual([len(c.kwargs["x"]) for c in runner.run.call_args_list], list(range(1, 9)))
        self.assertIsNot(runner.run.call_args.kwargs["w1_weight"], other.w1)
        for call in runner.run.call_args_list:
            self.assertTrue((call.kwargs["token_final_scales"] == .5).all())

    def test_two_cta_only_for_supported_verification_widths(self):
        tile = ((256, 128), (2, 1), False)
        tactic = (256, tile, tile)
        runner = self.fused.CuteDslMoEWrapper.return_value
        bulk = (256, tile, ((256, 128), (2, 2), False))
        runner.get_valid_tactics.return_value = [tactic, bulk]
        self.fi.fp4_quantize.side_effect = lambda x, *a, **kw: (
            torch.zeros(len(x), 128, dtype=torch.uint8), torch.zeros(len(x), 16, dtype=torch.uint8))
        with patch.dict(os.environ, OKTIN_Q4_VERIFY_MOE="1", OKTIN_Q4_PREFILL_MOE="1"):
            self.upload()
        for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 512, 4095, 4096):
            self.moe(torch.zeros(n, 256, dtype=torch.bfloat16), torch.zeros(n, 2, dtype=torch.int32),
                     torch.full((n, 2), 0.5))
            expected = bulk if n == 4096 else tactic if 4 <= n <= 8 else None
            self.assertEqual(runner.run.call_args.kwargs.get("tactic"), expected)

    def test_tactics_are_independently_optional_and_validated(self):
        from copy import deepcopy
        tile = ((256, 128), (2, 1), False)
        short = (256, tile, tile)
        bulk = (256, tile, ((256, 128), (2, 2), False))
        runner = self.fused.CuteDslMoEWrapper.return_value
        original = self.moe
        for v, p, supported, expected in (
                ("1", "0", [short, bulk], (short, None)),
                ("0", "1", [short, bulk], (None, bulk)),
                ("1", "1", [], (None, None))):
            self.moe = deepcopy(original)
            runner.get_valid_tactics.return_value = supported
            with patch.dict(os.environ, OKTIN_Q4_VERIFY_MOE=v, OKTIN_Q4_PREFILL_MOE=p):
                self.upload()
            self.assertEqual((self.moe.verify_tactic, self.moe.prefill_tactic), expected)

    def test_up_gate_interleave_and_mma_scale_mapping(self):
        self.upload()
        for i in range(2):
            for j in range(3):
                idx = i * 3 + j
                w, sf = ((self.moe.w2, self.moe.sf2) if j == 2 else (self.moe.w1, self.moe.sf1))
                self.assertEqual(sf.dtype, torch.float8_e4m3fn)
                self.assertTrue(sf.permute(5, 2, 4, 0, 1, 3).is_contiguous())
                rows = torch.arange(len(self.weights[idx]))
                dst = rows if j == 2 else rows // 64 * 128 + (1 - j) * 64 + rows % 64
                self.assertTrue(torch.equal(w[i, dst], self.weights[idx]))
                # Logical mapping (row, block) -> (row%32, row//32%4, row//128,
                # block%4, block//4, expert), independent of storage strides.
                b = torch.arange(self.scales[idx].shape[1])[None, :]
                r = dst[:, None]
                actual = sf.view(torch.uint8)[r % 32, r // 32 % 4, r // 128, b % 4, b // 4, i]
                self.assertTrue(torch.equal(actual, self.scales[idx]))

    def test_calibrated_activation_gains_and_router(self):
        self.upload()
        wrapper = self.fused.CuteDslMoEWrapper
        self.assertIs(wrapper.call_args.kwargs["use_cuda_graph"], True)
        self.assertIs(wrapper.call_args.kwargs["use_fused_finalize"], False)
        self.assertEqual(wrapper.call_args.kwargs["quant_mode"], "w4a4")
        x = torch.randn(3, 256, dtype=torch.bfloat16)
        ids = torch.tensor([[0, 1], [1, 0], [1, 0]], dtype=torch.int32)
        probs = torch.tensor([[.1, .2], [1., 0.], [.7, .3]])
        quant = self.fi.fp4_quantize
        quant.return_value = (torch.zeros(3, 128, dtype=torch.uint8), torch.zeros(3, 16, dtype=torch.uint8))
        run = wrapper.return_value.run
        run.return_value = x
        self.assertIs(self.moe(x, ids, probs), x)
        self.assertIs(quant.call_args.args[0], x)
        torch.testing.assert_close(quant.call_args.args[1], torch.tensor([2.]))
        self.assertIs(quant.call_args.kwargs["is_sf_swizzled_layout"], False)
        args = run.call_args.kwargs
        self.assertIs(args["token_selected_experts"], ids)
        self.assertIs(args["token_final_scales"], probs)
        self.assertEqual(args["x_sf"].shape, (3, 16, 1))
        self.assertEqual(args["x_sf"].dtype, torch.float8_e4m3fn)
        torch.testing.assert_close(args["w1_alpha"], torch.tensor([.5, 1.]))
        torch.testing.assert_close(args["fc2_input_scale"], torch.tensor([.5, .5]))
        torch.testing.assert_close(args["w2_alpha"], torch.tensor([6., 8.]))
        for bad in ((x.float(), ids, probs), (x, ids.long(), probs), (x, ids, probs.half()),
                    (x, ids[:, :1], probs[:, :1]), (x[..., None], ids, probs), (x[:, :128], ids, probs)):
            with self.assertRaises(ValueError):
                self.moe(*bad)

    def test_reject_invalid_or_incompatible_scales(self):
        for gain, act in ((torch.ones(1), torch.zeros(1)), (torch.ones(2), torch.ones(1)), (torch.ones(1), torch.ones(1).half()),
                          (torch.ones(1), torch.tensor([float("nan")])), (torch.zeros(1), torch.ones(1)),
                          (torch.tensor([3.]), torch.ones(1))):
            with self.subTest(gain=gain, act=act), self.assertRaisesRegex(ValueError, "scale"):
                self.moe.load(0, 0, self.weights[0], self.scales[0], gain, act)
                self.upload()


def gpu(bench=False):
    """Check actual checkpoint projection order, routing, graph replay and drift."""
    from pathlib import Path
    from statistics import median

    from weights import Weights, config

    root = Path(os.environ["CK"])
    lib = os.environ.get("OKTIN_NATIVE", "../../target/release/examples/libqwen4_native.so")
    cfg = config(root, 4096)
    torch.manual_seed(130)
    with Weights(root) as weights:
        def load(mode):
            with patch.dict(os.environ, {"OKTIN_CUDA_NVFP4_MOE": mode}):
                return Experts(weights, "layers.0.mlp.", cfg, native(lib))
        baseline, fast = load("w4a32"), load("w4a4")
        second = Experts(weights, "layers.1.mlp.", cfg, fast.api)
        assert fast.w4a4.runner is second.w4a4.runner

    x = torch.randn(4096, cfg.hidden_size, dtype=torch.bfloat16, device="cuda") * .25
    scores = torch.randn(len(x), cfg.num_experts, device=x.device)
    selected, ids = scores.topk(cfg.num_experts_per_tok)
    probs = selected.softmax(-1)

    def elapsed(fn):
        fn()
        edges = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
        for edge in edges:
            edge.record()
            fn()
        torch.cuda.synchronize()
        return median(a.elapsed_time(b) for a, b in zip(edges, edges[1:]))

    anchor = None
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 128, 512, 4096):
        args = x[:n], ids[:n], probs[:n]
        reference = baseline(*args).float()
        y = fast(*args)
        assert y.shape == args[0].shape and y.dtype == torch.bfloat16
        error = ((y.float() - reference).norm() / reference.norm()).item()
        assert error < .18, (n, error)
        assert torch.equal(y, fast(*args)), f"non-deterministic W4A4, n={n}"
        if n == 1:
            anchor = y[0]
        if n <= 8:
            assert torch.equal(anchor, y[0]), f"changed verification anchor, n={n}"
        print(f"rows={n} relative_L2_vs_w4a32={error:.5f}", flush=True)
        if bench and n in (1, 8, 128, 512, 4096):
            old = elapsed(lambda: baseline(*args))
            new = elapsed(lambda: fast(*args))
            print(f"rows={n} w4a32_ms={old:.4f} w4a4_ms={new:.4f}", flush=True)

    # Keep eight graph pools live, as in the speculative verifier. Repeat
    # two distinct layers to test 40 launches without loading the full model.
    inputs = [t[:8].clone() for t in (x, ids, probs)]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = {}
    with torch.cuda.stream(stream):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_reserved()
        for n in range(1, 9):
            args = [t[:n] for t in inputs]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(20):
                    replay = fast(*args), second(*args)
            graphs[n] = graph, replay
        reserved = torch.cuda.memory_reserved() - before
        print(f"40 MoE calls x 8 graph widths reserved_MiB={reserved / 2**20:.2f}", flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    for offset in (8, 16, 0):
        for dest, src in zip(inputs, (x, ids, probs)):
            dest.copy_(src[offset:offset + 8])
        for n, (graph, replay) in graphs.items():
            args = [t[:n] for t in inputs]
            graph.replay()
            assert not torch.equal(*replay), "two distinct W4A4 layers produced identical outputs"
            for layer, actual in zip((fast, second), replay):
                assert torch.equal(actual, layer(*args)), f"W4A4 CUDA Graph replay changed output, n={n}"
    print("PASS W4A4 checkpoint drift, verification anchors and changing graph inputs", flush=True)


if __name__ == "__main__":
    import sys

    if "--gpu" in sys.argv:
        with torch.inference_mode():
            gpu("--bench" in sys.argv)
    else:
        unittest.main()
