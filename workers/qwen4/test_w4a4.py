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

    def test_unsupported_geometry_fails_before_weight_load(self):
        cfg = SimpleNamespace(num_experts=256, hidden_size=2048, moe_intermediate_size=512,
                              num_experts_per_tok=8)
        api = self.load("w4a4")
        for field in vars(cfg):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "W4A4"):
                Experts(None, "", SimpleNamespace(**{**vars(cfg), field: 1}), api)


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
