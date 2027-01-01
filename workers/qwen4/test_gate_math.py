"""Independent, small checks of rounding at graph boundaries."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from attention import Attention, Delta
from model import Mixer, MoE, select_experts
from run import Engine


class GateMath(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(503)

    def data(self, *shape):
        return torch.randn(*shape, generator=self.rng).bfloat16()

    def test_beta_preserves_small_residuals(self):
        b = torch.tensor([[-2., 0., 1., 7., 8.]], dtype=torch.bfloat16)
        actual = Delta._beta(SimpleNamespace(fp32_gates=True), b)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, torch.special.expit(b.double()).float(), rtol=2e-7, atol=0)
        self.assertLess(float(actual[0, -1]), 1.)
        old = Delta._beta(SimpleNamespace(fp32_gates=False), b)
        self.assertEqual(float(old[0, -1]), 1.)
        self.assertTrue(torch.equal(old, b.sigmoid().float()))

    def test_existing_bf16_arithmetic_remains_available(self):
        x, y = self.data(3, 4, 16), self.data(3, 16)
        scale = self.data(3, 4, 1)
        calc = SimpleNamespace(fp32_gates=False)
        self.assertTrue(torch.equal(Mixer.combine(calc, x, y, scale), x + y[:, None, :] * scale))
        both = self.data(3, 64)
        self.assertTrue(torch.equal(MoE._activation(calc, both), F.silu(both[:, :32]) * both[:, 32:]))
        z = self.data(3, 64)
        calc.gain, calc.norm_gate, calc.gate, calc.eps = self.data(16), None, torch.sigmoid, 1e-6
        h = F.rms_norm(x.float(), (16,), eps=calc.eps).bfloat16()
        expected = ((h * calc.gain).flatten(1) * z.float().sigmoid()).bfloat16()
        self.assertTrue(torch.equal(Delta._gated(calc, x, z), expected))

    def test_bulk_warmup_uses_one_layer_of_each_type(self):
        class Index(Mock):
            pass
        gdn = Mock(spec=[])
        attn = Index(r=4, i=4, j=128)
        layers = [SimpleNamespace(attn=t, mlp=Mock()) for t in (gdn, attn, gdn, attn)]
        pos = SimpleNamespace(ids=torch.arange(8192), angles=Mock(return_value=None))
        model = SimpleNamespace(positions=pos, layers=layers, api=SimpleNamespace(fast_index=True), reset=Mock())
        eng = SimpleNamespace(model=model, chunk=512, c=SimpleNamespace(hidden_size=16, context=8192))
        Engine._warm_prefill(eng)
        for fn in (gdn, attn, model.reset, layers[0].mlp):
            fn.assert_called_once()
        self.assertEqual(gdn.call_args.args[0].shape, (512, 16))
        q, complete, width = attn._select.call_args.args
        self.assertEqual(q.shape, (512, 4, 128))
        self.assertEqual(width, 2048)
        self.assertTrue(torch.equal(complete, (pos.ids[:512] + 1) // 4))

    def test_fast_index_respects_width_and_fallback_order(self):
        a = Attention.__new__(Attention)
        a.r, a.budget, a.i, a.j = 4, 2048, 4, 128
        a.pool = torch.empty(4097, 128)
        a.positions = SimpleNamespace(ids=torch.arange(4097))
        a.api = SimpleNamespace(fast_index=True, fused_topk=Mock(return_value=0))
        q = torch.empty(2048, 4, 128, dtype=torch.bfloat16)
        end = torch.full((2048,), 4000, dtype=torch.long)
        op = Mock()
        with patch.dict("sys.modules", fast_qsa=SimpleNamespace(select=op)), patch("torch.cuda.current_stream"):
            self.assertIs(a._select(q, end, 4097), op.return_value)
            self.assertEqual(a._select(q, end, 4096).shape, (2048, 512))
            op.assert_called_once()
            a.api.fused_topk.assert_called_once()
            self.assertIs(a._select(q[:512], end[:512], 4096), op.return_value)
            self.assertIs(a._select(q[:2047], end[:2047], 4096), op.return_value)
            a.api.fused_topk = None
            self.assertIs(a._select(q, end, 4096), op.return_value)
        a._scores = Mock(return_value=torch.zeros(1, 513))
        idx = a._select(q[:1], end[:1], 513)
        self.assertEqual(idx.shape, (1, 512))
        self.assertTrue(torch.equal(idx, a._scores.return_value.topk(512, sorted=False).indices))

    def test_strided_gdn_without_inner_rounding(self):
        y = self.data(9, 2, 128)
        y[0] = 0
        z = self.data(9, 320)[:, 32:288]
        for gate in (torch.sigmoid, F.silu):
            d = SimpleNamespace(gate=gate, fp32_gates=True, eps=1e-6, gain=self.data(128), norm_gate=None)
            scale = F.rms_norm(y.double(), (128,), d.gain.double(), d.eps)
            expected = (scale.flatten(1) * gate(z.double())).bfloat16()
            actual = Delta._gated(d, y, z)
            self.assertTrue(torch.equal(actual, expected))

    def test_split_gdn_order_and_decode_width(self):
        d = Delta.__new__(Delta)
        d.api = SimpleNamespace(thor=False)
        d.inp = self.data(40, 16)
        d.parts, d.tiles, d.split_gdn = (24, 8, 4, 4), None, True
        x = self.data(9, 16)
        slices = d.inp.split(d.parts)
        d.split_gdn = False
        self.assertTrue(torch.equal(torch.cat(d._inputs(x), -1), F.linear(x, d.inp)))
        d.split_gdn = True
        for n in (1, 2, 7, 8, 9):
            with patch.object(F, "linear", wraps=F.linear) as gemm:
                parts = d._inputs(x[:n])
            self.assertEqual([tuple(c.args[1].shape) for c in gemm.call_args_list], [(32, 16), (8, 16)])
            self.assertEqual(gemm.call_args_list[-1].args[0].size(0), max(8, n))
            for actual, w in zip(parts, slices):
                self.assertTrue(torch.equal(actual, F.linear(x[:n], w)))

    def test_mixer_keeps_gate_and_injection_in_float(self):
        m = Mixer.__new__(Mixer)
        m.h, m.n, m.inject, m.eps = 16, 4, True, 1e-6
        m.fp32_gates = True
        m.api = SimpleNamespace(thor=False, fixed_hc=False)
        m.down, m.up = self.data(12, 64), self.data(64, 8)
        m.gain = self.data(4, 16)
        x, block = self.data(13, 4, 16), self.data(13, 16)
        norm = F.rms_norm(x.float(), (m.h,), eps=m.eps)
        streams = (norm * (1 + m.gain.float())).bfloat16().flatten(1)
        low, injection = F.linear(streams, m.down).float().split([8, 4], -1)
        gates = F.linear(F.silu(low / 4).bfloat16(), m.up).float().sigmoid()
        expected = (streams.float() * gates).view_as(x).mean(1).bfloat16()
        result, scale = m(x)
        self.assertTrue(torch.equal(result, expected))
        self.assertEqual(scale.dtype, torch.float32)
        combined = x.float() + block[:, None].float() * (2 * torch.sigmoid(injection / 4))[:, :, None]
        self.assertTrue(torch.equal(m.combine(x, block, scale), combined.bfloat16()))

    def test_shared_swiglu(self):
        both = self.data(9, 64)
        g, u = both.double().chunk(2, -1)
        expected = (g * torch.special.expit(g) * u).bfloat16()
        self.assertTrue(torch.equal(MoE._activation(SimpleNamespace(fp32_gates=True), both), expected))

    def test_equal_router_logits_use_expert_id(self):
        x = torch.zeros(3, 256, dtype=torch.bfloat16)
        x[1, 200] = 4
        x[2, 128:] = 10
        for renorm in (True, False):
            weights, ids = select_experts(x, 8, renorm, stable=True)
            self.assertEqual(ids.tolist(), [list(range(8)), [200, *range(7)], list(range(128, 136))])
            expected = x.double().softmax(-1).gather(1, ids.long())
            if renorm:
                expected /= expected.sum(-1, keepdim=True)
            torch.testing.assert_close(weights, expected.float())

    def test_padded_hc_excludes_extra_columns_from_injection(self):
        m = Mixer.__new__(Mixer)
        m.h, m.n, m.inject, m.eps = 16, 4, True, 1e-6
        m.fp32_gates = True
        m.api = SimpleNamespace(thor=False, fixed_hc=False)
        m.down, m.up = self.data(12, 64), self.data(64, 8)
        m.gain = self.data(4, 16)
        x = self.data(9, 4, 16)
        m.padded = F.pad(m.down, (0, 0, 0, 4), value=99.)
        with patch.object(F, "linear", wraps=F.linear) as gemm:
            _, long = m(x)
            _, short = m(x[:8])
        self.assertEqual([len(c.args[1]) for c in gemm.call_args_list], [16, 64, 12, 64])
        self.assertEqual(long.shape, (9, 4, 1))
        self.assertTrue(torch.equal(long[:8], short))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0), "needs Thor")
    def test_tied_cuda_router_and_noncontiguous_logits(self):
        x = self.data(257, 257).cuda().round()[:, :-1]
        x[0] = 0
        x[1, 200] = 100
        ref_ids = x.argsort(dim=1, descending=True, stable=True)[:, :8]
        for renorm in (False, True):
            probs, ids = select_experts(x, 8, renorm, stable=True)
            self.assertTrue(torch.equal(ids, ref_ids))
            ref = x.double().softmax(-1).gather(1, ref_ids)
            if renorm:
                ref = ref / ref.sum(-1, keepdim=True)
            torch.testing.assert_close(probs, ref.float(), rtol=2e-6, atol=1e-8)

    def test_fla_advances_existing_state_storage(self):
        d = Delta.__new__(Delta)
        d.state = torch.full((2, 4, 4), 3.)
        d.hk, d.dk, d.dv = 1, 4, 4
        d.a_log, d.dt_bias = torch.arange(2), torch.ones(2)
        qkv, a, b = self.data(32, 16), self.data(32, 2), self.data(32, 2)
        expected = self.data(32, 2, 4)
        log_decay = -a.float().abs()
        beta = b.float().sigmoid()
        def prepare(raw, rate, gate, alog, bias, hk, dk, dv):
            self.assertEqual((hk, dk, dv), (1, 4, 4))
            self.assertIs(raw, qkv)
            self.assertTrue(torch.equal(rate, a) and torch.equal(gate, b))
            self.assertIs(alog, d.a_log)
            self.assertIs(bias, d.dt_bias)
            return *raw.split((4, 4, 8), -1), log_decay, beta
        def chunk(q, k, v, g, update, initial_state, output_final_state):
            self.assertTrue(torch.equal(torch.cat((q, k, v), -1)[0], qkv))
            self.assertTrue(torch.equal(g, log_decay[None]))
            self.assertTrue(torch.equal(update, beta[None]))
            self.assertIs(output_final_state, True)
            self.assertTrue(torch.equal(initial_state, d.state[None]))
            return expected[None], initial_state + 2
        d.fla = prepare, chunk
        initial = d.state
        self.assertTrue(torch.equal(d._prefill(qkv, a, b), expected))
        self.assertIs(d.state, initial)
        self.assertTrue(torch.all(d.state == 5))

    def test_prefill_e4m3_preserves_decode_and_tail_paths(self):
        d = Delta.__new__(Delta)
        d.api = SimpleNamespace(thor=False)
        d.inp = self.data(40, 16)
        d.parts, d.tiles, d.split_gdn = (24, 8, 4, 4), None, True
        x = self.data(528, 16)
        qkvz = self.data(528, 32)
        d.fp8_in = Mock(side_effect=lambda rows: qkvz[:len(rows)])
        for n in (1, 8, 112, 127, 128, 129, 256, 511, 512, 513, 528):
            raw, z, a, b = d._inputs(x[:n])
            expected = qkvz[:n] if n in (128, 256, 512, 528) else F.linear(x[:n], d.inp[:32])
            self.assertTrue(torch.equal(torch.cat((raw, z), -1), expected))
            self.assertTrue(torch.equal(torch.cat((a, b), -1), F.linear(x[:n], d.inp[32:])))
        self.assertEqual(d.fp8_in.call_count, 4)

    def test_prefill_tail_uses_chunk_operator_and_rewind_keeps_native_state(self):
        d = Delta.__new__(Delta)
        d.api = SimpleNamespace(thor=False, oktin_q4_gdn=Mock(return_value=0))
        d.hv, d.dv, d.hk, d.dk = 2, 4, 1, 4
        d.fla, d.chunk_gdn, d.fp8_out, d.fp32_gates = (Mock(), Mock()), None, None, True
        d.proj, d.state = self.data(8, 8), torch.zeros(2, 4, 4)
        d.bias, d.rate = torch.zeros(2), -torch.ones(2)
        d.conv = lambda raw, rewind: raw
        d._inputs = lambda x: (x, x, x[:, :2], x[:, 2:4])
        d._prefill = Mock(side_effect=lambda qkv, a, b: qkv)
        d._gated = lambda out, z: z
        for n, rewind, expected in ((8, None, False), (127, None, False), (128, None, True),
                                    (128, [], False), (3968, None, True), (4096, None, True)):
            with patch("torch.cuda.current_stream"):
                d(self.data(n, 8), rewind=rewind)
            self.assertEqual(d._prefill.called, expected)
            self.assertEqual(d.api.oktin_q4_gdn.called, not expected)
            d._prefill.reset_mock()
            d.api.oktin_q4_gdn.reset_mock()
