"""Opt-in Thor output projections and fused verification regression checks."""
import os
from statistics import median
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from attention import Attention
from model import Mixer
from projections import CheckedFP8, output_projection, fixed_panel
from weights import _gather_order, native


def timed_ms(fn):
    fn()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
    for event in events:
        event.record()
        fn()
    torch.cuda.synchronize()
    return median(a.elapsed_time(b) for a, b in zip(events, events[1:]))


def graph_ms(fn):
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    times = [torch.cuda.Event(enable_timing=True) for _ in range(22)]
    for event in times:
        event.record()
        graph.replay()
    torch.cuda.synchronize()
    return sorted(a.elapsed_time(b) for a, b in zip(times, times[1:]))[10]


class ErrorBudget(unittest.TestCase):
    def test_boundary_and_nonfinite(self):
        ref = torch.ones(8, 32)
        for value in (2. ** 59, 2. ** -80):
            extreme = torch.full((1, 2048), value, dtype=torch.bfloat16)
            self.assertTrue(CheckedFP8.accept(extreme, extreme))
            self.assertFalse(CheckedFP8.accept(extreme, extreme * 1.125))
            self.assertFalse(CheckedFP8.accept(extreme, extreme * 0))
            self.assertFalse(CheckedFP8.accept(extreme * 0, extreme))
        self.assertTrue(CheckedFP8.accept(ref, ref * 1.04))
        self.assertFalse(CheckedFP8.accept(ref, ref * 1.06))
        self.assertFalse(CheckedFP8.accept(ref, ref * float("inf")))
        self.assertFalse(CheckedFP8.accept(ref, ref * float("nan")))
        self.assertFalse(CheckedFP8.accept(ref * 0, ref))
        self.assertTrue(CheckedFP8.accept(ref * 0, ref * 0))
        one_bad = ref.clone()
        one_bad[-1] += .06
        self.assertFalse(CheckedFP8.accept(ref, one_bad))

    def test_topk_compatibility_probe(self):
        arange = torch.arange

        def gather(scores, k, *, sorted):
            self.assertFalse(sorted)
            self.assertEqual(k, 512)
            self.assertTrue((scores[0, :7] == 0).all())
            self.assertTrue(torch.isneginf(scores[0, 7:]).all())
            self.assertEqual((scores[1] > 0).sum().item(), 64)
            idx = arange(scores.size(1))
            self.assertTrue(torch.equal(scores[1] > 0, (idx % (len(idx) // 64)) == 3))
            larger = scores > 0
            larger[0] = torch.isfinite(scores[0])
            return SimpleNamespace(indices=larger.int().argsort(dim=1, descending=True, stable=True)[:, :k])

        def sorted_by_score(scores, k, *, sorted):
            return SimpleNamespace(indices=scores.argsort(dim=1, descending=True, stable=True)[:, :k])

        with patch.object(torch, "arange", side_effect=lambda n, **kw: arange(n)):
            with patch.object(torch.Tensor, "topk", gather):
                self.assertTrue(_gather_order())
            with patch.object(torch.Tensor, "topk", sorted_by_score):
                self.assertFalse(_gather_order())
            with patch.object(torch.Tensor, "topk", return_value=SimpleNamespace(indices=arange(512))):
                self.assertFalse(_gather_order())

    def test_bind_only_supported_modes(self):
        with (patch.dict(os.environ, OKTIN_PREFILL_CHUNK="4096", OKTIN_Q4_VERIFY_QSA="1",
                         OKTIN_Q4_FUSED_TOPK="1", OKTIN_Q4_FUSED_QSA="0"),
              patch("weights.C.CDLL", side_effect=lambda _: Mock()),
              patch("torch.cuda.get_device_capability", return_value=(11, 0)),
              patch("weights._gather_order", side_effect=(False, True))):
            first = native("stub")
            self.assertIsNone(first.fused_topk)
            self.assertIsNone(first.fused_qsa)
            self.assertIs(first.verify_qsa, first.oktin_q4_qsa_fused)
            self.assertEqual(len(first.verify_qsa.argtypes), 9)
            second = native("stub")
            self.assertIs(second.fused_topk, second.oktin_q4_index_topk)
            self.assertEqual(len(second.fused_topk.argtypes), 8)

    def test_mixer_stream_count_scales_each_projection(self):
        mixer = Mixer.__new__(Mixer)
        mixer.n, mixer.h, mixer.eps = 2, 4, 1e-6
        mixer.api = SimpleNamespace(fixed_hc=False, thor=False, oktin_q4_hc_mix=Mock(return_value=0))
        mixer.gain, mixer.inject = 1, True
        mixer.down = torch.eye(8, dtype=torch.bfloat16)
        mixer.up = torch.ones(8, 6, dtype=torch.bfloat16)
        x = torch.arange(16, dtype=torch.bfloat16).view(2, 2, 4)
        with patch("model.stream_norm", return_value=x), patch("torch.cuda.current_stream"):
            _, scale = mixer(x)
            self.assertTrue(torch.equal(scale.squeeze(-1), 2 * (x[:, 1, 2:] / 2).sigmoid()))

    def test_mixer_leaves_short_verification_alone(self):
        mixer = Mixer.__new__(Mixer)
        mixer.api = SimpleNamespace(fixed_hc=True, thor=False)
        mixer.up = torch.eye(4)
        weight = torch.eye(4)
        with patch("model.fixed_panel") as panel:
            x = torch.randn(9, 4)
            for w in (weight, mixer.up):
                self.assertIs(mixer._project(x, w), panel.return_value)
                self.assertTrue(torch.equal(mixer._project(x[:8], w), x[:8]))
            mixer.api.fixed_hc = False
            self.assertTrue(torch.equal(mixer._project(x, weight), x))
            self.assertEqual(panel.call_count, 2)

    def test_short_kernel_failure_and_unsupported_fallback(self):
        layer = Attention.__new__(Attention)
        layer.h, layer.k, layer.d = 16, 2, 256
        layer.keys = torch.zeros(1, 2, 256, dtype=torch.bfloat16)
        layer.values = torch.ones_like(layer.keys)
        verify = Mock(return_value=801)
        layer.api = SimpleNamespace(thor=True, bulk=True, verify_qsa=verify,
                                    oktin_q4_qsa=Mock(side_effect=AssertionError))
        q = torch.zeros(8, 16, 256, dtype=torch.bfloat16)
        rows = torch.zeros(8, 2051, dtype=torch.long)
        valid = torch.zeros_like(rows, dtype=torch.bool)
        valid[:, 0] = True
        with patch("torch.cuda.current_stream", return_value=SimpleNamespace(cuda_stream=42)):
            for n in (1, 8):
                out = layer._sparse(q[:n], rows[:n], valid[:n])
                self.assertTrue((out == 1).all())
                self.assertEqual(verify.call_args.args[-3:], (n, 1, 42))
            verify.return_value = 7
            with self.assertRaisesRegex(RuntimeError, "QSA"):
                layer._sparse(q, rows, valid)
            verify.return_value = 0
            self.assertEqual(layer._sparse(q, rows, valid).shape, (8, 4096))
            self.assertEqual(verify.call_count, 4)

    def test_index_geometry_and_segment_scratch(self):
        layer = Attention.__new__(Attention)
        layer.r, layer.budget, layer.i, layer.j = 4, 2048, 4, 128
        layer.pool = torch.zeros(65536, 128, dtype=torch.bfloat16)
        layer.api = SimpleNamespace(fused_topk=Mock(return_value=0))
        layer._scores = Mock(side_effect=LookupError)
        q = torch.zeros(4097, 4, 128, dtype=torch.bfloat16)
        end = torch.zeros(4097, dtype=torch.long)
        with patch("torch.cuda.current_stream", return_value=SimpleNamespace(cuda_stream=42)):
            for n, m in ((2048, 512), (4096, 4096), (2048, 4097), (2048, 65536)):
                selected = layer._select(q[:n], end[:n], m)
                self.assertEqual(selected.shape, (n, 512))
                args = layer.api.fused_topk.call_args.args
                self.assertEqual(args[-3:], (n, m, 42))
                self.assertEqual(args[3] is None, m <= 4096)
            for n, m in ((2047, 512), (4097, 512), (2048, 511), (2048, 65537)):
                with self.assertRaises(LookupError):
                    layer._select(q[:n], end[:n], m)
            layer.api.fused_topk.return_value = 801
            with self.assertRaises(LookupError):
                layer._select(q[:2048], end[:2048], 512)
            layer.api.fused_topk = None
            layer.positions = SimpleNamespace(ids=torch.arange(528))
            layer._scores = lambda query, count: torch.arange(count).float().expand(len(query), -1).clone()
            chosen = layer._select(q[:1], torch.tensor([512]), 528)
            self.assertTrue(torch.equal(chosen.sort().values[0], torch.arange(512)))
            layer.api.fused_topk = Mock(return_value=1)
            with self.assertRaisesRegex(RuntimeError, "index"):
                layer._select(q[:2048], end[:2048], 512)

    def test_fixed_panel_pads_only_the_tail(self):
        for n in (9, 128, 129, 263):
            x = torch.randn(n, 12, dtype=torch.bfloat16)
            weight = torch.randn(4, 12, dtype=x.dtype)
            def multiply(a, b, *, out_dtype):
                self.assertEqual(a.shape, (128, 12))
                self.assertIs(out_dtype, torch.float32)
                return a.float() @ b.float()
            with patch.object(torch, "mm", side_effect=multiply) as mm:
                got = fixed_panel(x, weight)
            self.assertEqual(mm.call_count, (n + 127) // 128)
            self.assertTrue(torch.equal(got, F.linear(x.float(), weight.float()).bfloat16()))

    def test_projection_dispatch(self):
        packed = Mock()
        x = torch.randn(4097, 4)
        weight = torch.randn(3, 4)
        with patch("projections.project") as base, patch("torch.cuda.is_current_stream_capturing") as capture:
            capture.return_value = False
            for n in (8, 496, 511, 512, 513, 1024, 4096, 4097):
                fast = n in (512, 1024, 4096)
                result = output_projection(None, x[:n], weight, packed)
                self.assertIs(result, (packed.apply if fast else base).return_value)
            for view in (x[:512, ::2], x[:512]):
                capture.return_value = view.is_contiguous()
                self.assertIs(output_projection(None, view, weight, packed), base.return_value)
            self.assertIs(output_projection(None, x[:512], weight, None), base.return_value)

    def test_fp8_pack_and_reference_fallback(self):
        w = torch.eye(4, dtype=torch.bfloat16)
        x = torch.ones(512, 4, dtype=w.dtype)
        packed = CheckedFP8(w)
        self.assertAlmostEqual(packed.scale.item(), 1 / 448)
        self.assertEqual(packed.packed.float().max().item(), 448)
        with patch.object(torch, "_scaled_mm", create=True) as mm:
            mm.return_value = x.clone()
            self.assertIs(packed.apply(x, w), mm.return_value)
            self.assertIs(mm.call_args.kwargs["use_fast_accum"], False)
            mm.return_value[128] = 0
            self.assertTrue(torch.equal(packed.apply(x, w), x))

    def test_pack_shape_and_device(self):
        weight = SimpleNamespace(shape=(2048, 4096), dtype=torch.bfloat16, is_cuda=True)
        api = SimpleNamespace(bulk=True)
        with patch.dict(os.environ, OKTIN_Q4_FP8_OUT="1"), patch.object(
                CheckedFP8, "__init__", return_value=None), patch.object(torch, "_scaled_mm", create=True):
            self.assertIsInstance(CheckedFP8.prepare(api, weight), CheckedFP8)
            for obj, name, bad in ((api, "bulk", False), (weight, "shape", (2048, 1024)),
                                   (weight, "dtype", torch.float32), (weight, "is_cuda", False)):
                with patch.object(obj, name, bad):
                    self.assertIsNone(CheckedFP8.prepare(api, weight))

    def test_disabled_and_invalid_mode(self):
        with patch.dict(os.environ, OKTIN_Q4_FP8_OUT="0"):
            self.assertIsNone(CheckedFP8.prepare(None, None))
        with patch.dict(os.environ, OKTIN_Q4_FP8_OUT="all"):
            with self.assertRaises(ValueError):
                CheckedFP8.prepare(None, None)


@unittest.skipUnless(torch.cuda.is_available() and "OKTIN_NATIVE" in os.environ, "Thor bridge")
class Projections(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(138)
        with patch.dict(os.environ, OKTIN_PREFILL_CHUNK="4096", OKTIN_Q4_VERIFY_QSA="1",
                        OKTIN_Q4_FP8_OUT="1"):
            self.api = native(os.environ["OKTIN_NATIVE"])

    def test_fp8(self):
        from weights import Weights
        with Weights(Path(os.environ["CK"])) as weights:
            for name in ("layers.0.linear_attn.out_proj", "layers.3.self_attn.o_proj"):
                weight = weights.cuda(name + ".weight")
                with patch.dict(os.environ, OKTIN_Q4_FP8_OUT="1"):
                    packed = CheckedFP8.prepare(self.api, weight)
                self.assertIsNotNone(packed)
                x = weight.new_empty(4096, weight.size(1)).normal_()
                ref = F.linear(x, weight)
                y = output_projection(self.api, x, weight, packed)
                error = (ref.float() - y.float()).norm() / ref.float().norm()
                print(name, "relative error", error.item())
                self.assertGreater(float(error), 0)
                self.assertLess(float(error), .05)
                print("4096 rows, ms BF16 / checked E4M3", timed_ms(lambda: F.linear(x, weight)),
                      timed_ms(lambda: output_projection(self.api, x, weight, packed)))
                packed.scale.zero_()
                self.assertTrue(torch.equal(output_projection(self.api, x, weight, packed), ref))
                with patch.object(packed, "apply", side_effect=AssertionError):
                    short = output_projection(self.api, x[:8], weight, packed)
                    self.assertTrue(torch.equal(short, output_projection(self.api, x[:8], weight, None)))

    def test_panel_boundaries(self):
        for rows, width in ((260, 8192), (256, 8192), (8192, 256)):
            x = torch.randn(4096, width, device="cuda", dtype=torch.bfloat16)
            weight = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
            full = fixed_panel(x, weight)
            self.assertEqual(full.dtype, x.dtype)
            for n in (9, 95, 128, 129, 512, 3968):
                self.assertTrue(torch.equal(full[-n:], fixed_panel(x[-n:], weight)))
            ref = F.linear(x.float(), weight.float())
            self.assertLess(float((full.float() - ref).norm() / ref.norm()), .004)

    def test_verify(self):
        a = Attention.__new__(Attention)
        a.api = self.api
        a.h, a.k, a.d = 16, 2, 256
        a.keys = torch.randn(131072, 2, 256, device="cuda", dtype=torch.bfloat16)
        a.values = torch.randn_like(a.keys)
        q = a.keys.new_empty(8, 16, 256).normal_()
        rows = torch.randint(len(a.keys), (8, 2051), device="cuda")
        valid = torch.rand_like(rows, dtype=torch.float32) > .1
        valid[:, -3:] = False
        valid[1, 1:] = False
        valid[:, 0] = True
        fused = self.api.verify_qsa
        self.assertIsNotNone(fused)

        def run():
            return a._sparse(q[:n], rows[:n], valid[:n])
        for n in range(1, 9):
            self.api.verify_qsa = None
            expected = run()
            base_ms = graph_ms(run)
            self.api.verify_qsa = fused
            got = run()
            ms = graph_ms(run)
            print("verify", n, "ms", round(base_ms, 4), round(ms, 4),
                  "different", int((expected != got).sum()))
            torch.testing.assert_close(got, expected, rtol=.01, atol=.002)
            if n == 1:
                anchor = got[0]
            self.assertTrue(torch.equal(anchor, got[0]))
