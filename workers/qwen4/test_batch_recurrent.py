"""Independent-sequence recurrence, slot reuse and CUDA-graph parity tests."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import importlib.util
import sys
from pathlib import Path

if not all(importlib.util.find_spec(m) for m in ("torch", "triton")):
    raise unittest.SkipTest("requires PyTorch and Triton")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F

from batch_recurrent import BatchDelta, BatchLexical
from model import Lexical
from attention import Conv

DEVICE = "cuda"


def normal(api, x, weight, eps):
    value = x.float()
    return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps) * weight).to(x.dtype)


class FakeDelta:
    def __init__(self, hk=2, hv=4, dk=128, dv=16):
        self.hk, self.hv, self.dk, self.dv = hk, hv, dk, dv
        self.parts = (2 * self.hk * self.dk + self.hv * self.dv,
                      self.hv * self.dv, self.hv, self.hv)
        self.weight = torch.randn(sum(self.parts), 64, device=DEVICE, dtype=torch.bfloat16) * 0.04
        self.state = torch.zeros(self.hv, self.dv, self.dk, device=DEVICE)
        taps = torch.randn(self.parts[0], 1, 4, device=DEVICE, dtype=torch.bfloat16) * 0.2
        self.conv = Conv(taps)
        self.rate = -torch.rand(self.hv, device=DEVICE)
        self.bias = torch.randn(self.hv, device=DEVICE) * 0.1
        self.fp32_gates = True

    def _inputs(self, x):
        return F.linear(x, self.weight).split(self.parts, -1)

    def _beta(self, b):
        return b.float().sigmoid().contiguous()

    def _output(self, out, z):
        return (out.flatten(1).float() * z.float().sigmoid()).to(out.dtype)


def reference_delta(d, x):
    raw, z, a, b = d._inputs(x)
    qkv = d.conv(raw).float()
    q, k, v = qkv.split((d.hk * d.dk, d.hk * d.dk, d.hv * d.dv), -1)
    def prepare(t):
        t = t.view(d.hk, d.dk)
        return (t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(d.hv // d.hk, 0)
    q = prepare(q) / math.sqrt(d.dk)
    k = prepare(k)
    v = v.view(d.hv, d.dv)
    decay = (d.rate * F.softplus(a.float() + d.bias)).exp().view(d.hv, 1, 1)
    beta = d._beta(b).view(d.hv, 1)
    decayed = d.state * decay
    residual = v - (decayed * k[:, None, :]).sum(-1)
    d.state.copy_(decayed + (beta * residual)[:, :, None] * k[:, None, :])
    out = (d.state * q[:, None, :]).sum(-1).to(x.dtype).unsqueeze(0)
    return d._output(out, z)


def make_lexical():
    p = Lexical.__new__(Lexical)
    p.c = SimpleNamespace(ngram_size=3, heads_per_ngram=2, hc_count=2, hidden_size=64, rms_norm_eps=1e-5)
    p.api = None
    p.eos = 2
    p.mult = torch.tensor([1009, 1000003, 104729], device=DEVICE, dtype=torch.long)
    p.sizes = torch.tensor([12, 13, 11, 14], device=DEVICE, dtype=torch.long)
    p.offset = torch.tensor([0, 12, 25, 36], device=DEVICE, dtype=torch.long)
    p.prev = torch.full((2,), p.eos, device=DEVICE, dtype=torch.long)
    table = torch.randn(50, 8, device=DEVICE).clamp(-4, 4).to(torch.float8_e4m3fn)
    p.data = table.view(torch.uint8)
    p.scale = torch.tensor(0.5, device=DEVICE)
    p.gain = [torch.ones(2, 64, device=DEVICE) for _ in range(3)]
    p.kv = torch.randn(3 * 64, 4 * 8, device=DEVICE, dtype=torch.bfloat16) * 0.03
    p.conv = Conv(torch.randn(128, 1, 4, device=DEVICE, dtype=torch.bfloat16) * 0.1, 3)
    return p


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class BatchRecurrentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(613)

    def test_delta_independent_slots_reordered_and_graph(self):
        d = FakeDelta()
        batch = BatchDelta(d, 18)
        refs = []
        for slot in range(18):
            d.state.copy_(torch.randn_like(d.state) * 0.01)
            d.conv.history.copy_(torch.randn_like(d.conv.history) * 0.02)
            batch.save(slot)
            refs.append((d.state.clone(), d.conv.history.clone()))
        exact_histories = [history.clone() for _, history in refs]
        for count in (1, 2, 3, 4, 5, 8, 15, 16):
            selected = torch.randperm(18, device=DEVICE)[:count]
            ids = selected.cpu().tolist()
            x = torch.randn(count, 64, device=DEVICE, dtype=torch.bfloat16)
            actual = batch(x, selected)
            # The batch projection can differ from one-row cuBLAS at BF16 boundaries.
            # History must exactly contain the actual batched projection, while the
            # independent one-row reference still checks output/state with tolerance.
            batch_raw = d._inputs(x)[0]
            expected = []
            for i, slot in enumerate(ids):
                exact_histories[slot] = torch.cat((exact_histories[slot][1:], batch_raw[i:i+1]))
                d.state.copy_(refs[slot][0]); d.conv.history.copy_(refs[slot][1])
                expected.append(reference_delta(d, x[i:i+1]))
                refs[slot] = (d.state.clone(), d.conv.history.clone())
            torch.testing.assert_close(actual.float(), torch.cat(expected).float(), rtol=0.03, atol=0.003)
            for slot in ids:
                torch.testing.assert_close(batch.state[slot], refs[slot][0], rtol=0.003, atol=0.00005)
                torch.testing.assert_close(batch.history[slot], exact_histories[slot], rtol=0, atol=0)
        # Capture uses only device metadata; slot selection changes on replay.
        static_x = torch.randn(3, 64, device=DEVICE, dtype=torch.bfloat16)
        static_slots = torch.tensor([0, 2, 4], device=DEVICE, dtype=torch.long)
        batch(static_x, static_slots)  # JIT warmup
        for slot in (0, 2, 4):
            d.state.copy_(refs[slot][0]); d.conv.history.copy_(refs[slot][1]); batch.save(slot)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = batch(static_x, static_slots)
        graph.replay()
        for slot in (0, 2, 4):
            d.state.copy_(refs[slot][0]); d.conv.history.copy_(refs[slot][1])
            reference_delta(d, static_x[(0, 2, 4).index(slot):(0, 2, 4).index(slot)+1])
            refs[slot] = (d.state.clone(), d.conv.history.clone())
        static_slots.copy_(torch.tensor([4, 0, 2], device=DEVICE))
        graph.replay()
        expected = []
        for i, slot in enumerate((4, 0, 2)):
            d.state.copy_(refs[slot][0]); d.conv.history.copy_(refs[slot][1])
            expected.append(reference_delta(d, static_x[i:i+1]))
        torch.testing.assert_close(out.float(), torch.cat(expected).float(), rtol=0.03, atol=0.003)
        batch.clear(4)
        assert torch.count_nonzero(batch.state[4]) == 0
        assert torch.count_nonzero(batch.history[4]) == 0

    def test_lexical_independent_history_eos_and_reuse(self):
        p = make_lexical()
        batch = BatchLexical(p, 8)
        refs = []
        for slot in range(8):
            p.prev.copy_(torch.tensor([2 if slot % 2 else slot + 3, slot + 10], device=DEVICE))
            p.conv.history.copy_(torch.randn_like(p.conv.history) * 0.01)
            batch.save(slot)
            refs.append((p.prev.clone(), p.conv.history.clone()))
        with patch("model.stream_norm", normal), patch("batch_recurrent.stream_norm", normal):
            for count in (1, 2, 3, 4, 7, 8):
                selected = torch.randperm(8, device=DEVICE)[:count]
                slots = selected.cpu().tolist()
                x = torch.randn(count, 2, 64, device=DEVICE, dtype=torch.bfloat16)
                ids = torch.arange(count, device=DEVICE, dtype=torch.long) + 2
                actual = batch(x, ids, selected)
                expected = []
                for i, slot in enumerate(slots):
                    p.prev.copy_(refs[slot][0]); p.conv.history.copy_(refs[slot][1])
                    expected.append(p(x[i:i+1], ids[i:i+1]))
                    refs[slot] = (p.prev.clone(), p.conv.history.clone())
                torch.testing.assert_close(actual.float(), torch.cat(expected).float(), rtol=0.02, atol=0.01)
                for slot in slots:
                    assert torch.equal(batch.prev[slot], refs[slot][0])
                    torch.testing.assert_close(batch.history[slot].float(), refs[slot][1].float(), rtol=0, atol=0.001)
            # A captured graph must read new token IDs and slot mappings at replay.
            static_x = torch.randn(3, 2, 64, device=DEVICE, dtype=torch.bfloat16)
            static_ids = torch.tensor([2, 4, 6], device=DEVICE)
            static_slots = torch.tensor([0, 2, 4], device=DEVICE)
            batch(static_x, static_ids, static_slots)
            for slot in (0, 2, 4):
                p.prev.copy_(refs[slot][0]); p.conv.history.copy_(refs[slot][1]); batch.save(slot)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_out = batch(static_x, static_ids, static_slots)
            graph.replay()
            for i, slot in enumerate((0, 2, 4)):
                p.prev.copy_(refs[slot][0]); p.conv.history.copy_(refs[slot][1])
                p(static_x[i:i+1], static_ids[i:i+1])
                refs[slot] = (p.prev.clone(), p.conv.history.clone())
            static_slots.copy_(torch.tensor([4, 0, 2], device=DEVICE))
            static_ids.copy_(torch.tensor([8, 2, 7], device=DEVICE))
            graph.replay()
            expected = []
            for i, slot in enumerate((4, 0, 2)):
                p.prev.copy_(refs[slot][0]); p.conv.history.copy_(refs[slot][1])
                expected.append(p(static_x[i:i+1], static_ids[i:i+1]))
            torch.testing.assert_close(graph_out.float(), torch.cat(expected).float(), rtol=0.02, atol=0.01)
            batch.clear(1)
            assert torch.all(batch.prev[1] == p.eos)
            assert torch.count_nonzero(batch.history[1]) == 0
            p.prev.fill_(p.eos); p.conv.history.zero_(); batch.save(1)
            x = torch.randn(1, 2, 64, device=DEVICE, dtype=torch.bfloat16)
            ids = torch.tensor([4], device=DEVICE)
            torch.testing.assert_close(batch(x, ids, torch.tensor([1], device=DEVICE)).float(), p(x, ids).float(), rtol=0.02, atol=0.01)


    def test_grouped_prefill_graph_replay_with_new_lengths_and_slots(self):
        d, p = FakeDelta(), make_lexical()
        gd, lp = BatchDelta(d, 9), BatchLexical(p, 9)
        n, width = 3, 4
        slots = torch.tensor([4, 1, 7], device=DEVICE, dtype=torch.long)
        lengths = torch.tensor([4, 2, 1], device=DEVICE, dtype=torch.long)
        x = torch.randn(n * width, 64, device=DEVICE, dtype=torch.bfloat16)
        lx = torch.randn(n * width, 2, 64, device=DEVICE, dtype=torch.bfloat16)
        ids = torch.arange(n * width, device=DEVICE, dtype=torch.long) % 9
        with patch("model.stream_norm", normal), patch("batch_recurrent.stream_norm", normal):
            gd(x, slots, lengths); lp(lx, ids, slots, lengths)  # JIT warmup
            for slot in (4, 1, 7):
                gd.clear(slot); lp.clear(slot)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                gout, lout = gd(x, slots, lengths), lp(lx, ids, slots, lengths)
            for order, counts in (((4, 1, 7), (4, 2, 1)), ((7, 4, 1), (2, 0, 3))):
                for slot in (4, 1, 7):
                    gd.clear(slot); lp.clear(slot)
                slots.copy_(torch.tensor(order, device=DEVICE))
                lengths.copy_(torch.tensor(counts, device=DEVICE))
                graph.replay()
                gref, lref = [], []
                for row, count in enumerate(counts):
                    d.state.zero_(); d.conv.history.zero_(); p.reset()
                    for t in range(width):
                        i = row * width + t
                        if t < count:
                            gref.append(reference_delta(d, x[i:i+1]))
                            lref.append(p(lx[i:i+1], ids[i:i+1]))
                        else:
                            gref.append(torch.zeros(1, d.hv * d.dv, device=DEVICE, dtype=x.dtype))
                            lref.append(torch.zeros(1, 2, 64, device=DEVICE, dtype=lx.dtype))
                torch.testing.assert_close(gout.float(), torch.cat(gref).float(), rtol=0.03, atol=0.003)
                torch.testing.assert_close(lout.float(), torch.cat(lref).float(), rtol=0.02, atol=0.01)

    def test_grouped_delta_real_geometry_sixteen_sequences(self):
        d = FakeDelta(hk=16, hv=32, dk=128, dv=128)
        batch = BatchDelta(d, 18)
        slots = torch.tensor([17, 0, 15, 2, 13, 4, 11, 6, 9, 8, 7, 10, 5, 12, 3, 14], device=DEVICE)
        counts = [2, 1, 0, 2] * 4
        lengths = torch.tensor(counts, device=DEVICE)
        x = torch.randn(32, 64, device=DEVICE, dtype=torch.bfloat16)
        actual = batch(x, slots, lengths)
        expected = []
        for row, count in enumerate(counts):
            d.state.zero_(); d.conv.history.zero_()
            for t in range(2):
                i = 2 * row + t
                expected.append(reference_delta(d, x[i:i+1]) if t < count else
                                torch.zeros(1, d.hv * d.dv, device=DEVICE, dtype=x.dtype))
            torch.testing.assert_close(batch.state[int(slots[row])], d.state, rtol=0.003, atol=0.00005)
        torch.testing.assert_close(actual.float(), torch.cat(expected).float(), rtol=0.03, atol=0.003)

    def test_grouped_delta_prefill_sparse_slots_padded_and_decode(self):
        d = FakeDelta()
        batch = BatchDelta(d, 24)
        n, width = 16, 5
        slots = [22, 1, 17, 3, 21, 8, 14, 5, 23, 0, 9, 19, 4, 12, 6, 15]
        lens = [5, 4, 0, 1, 3, 2, 5, 1, 4, 5, 2, 0, 3, 5, 1, 4]
        slot_ids = torch.tensor(slots, device=DEVICE, dtype=torch.long)
        lengths = torch.tensor(lens, device=DEVICE, dtype=torch.long)
        x = torch.randn(n * width, 64, device=DEVICE, dtype=torch.bfloat16)
        actual = batch(x, slot_ids, lengths)
        batch_raw = d._inputs(x)[0].view(n, width, -1)
        refs, outputs = [], []
        for row, count in enumerate(lens):
            d.state.zero_(); d.conv.history.zero_()
            row_out = [reference_delta(d, x[row * width + t:row * width + t + 1]) for t in range(count)]
            refs.append((d.state.clone(), d.conv.history.clone()))
            row_out += [torch.zeros(1, d.hv * d.dv, device=DEVICE, dtype=x.dtype) for _ in range(width - count)]
            outputs.extend(row_out)
        torch.testing.assert_close(actual.float(), torch.cat(outputs).float(), rtol=0.03, atol=0.003)
        for row, slot in enumerate(slots):
            torch.testing.assert_close(batch.state[slot], refs[row][0], rtol=0.003, atol=0.00005)
            history = torch.cat((torch.zeros_like(d.conv.history), batch_raw[row, :lens[row]]))
            torch.testing.assert_close(batch.history[slot], history[-len(d.conv.history):], rtol=0, atol=0)
        next_x = torch.randn(n, 64, device=DEVICE, dtype=x.dtype)
        actual = batch(next_x, slot_ids)
        expected = []
        for row, _ in enumerate(slots):
            d.state.copy_(refs[row][0]); d.conv.history.copy_(refs[row][1])
            expected.append(reference_delta(d, next_x[row:row+1]))
        torch.testing.assert_close(actual.float(), torch.cat(expected).float(), rtol=0.03, atol=0.003)

    def test_grouped_lexical_prefill_padding_eos_and_decode(self):
        p = make_lexical()
        batch = BatchLexical(p, 20)
        n, width = 16, 5
        slots = [18, 1, 17, 3, 12, 8, 14, 5, 19, 0, 9, 11, 4, 16, 6, 15]
        lens = [5, 4, 0, 1, 3, 2, 5, 1, 4, 5, 2, 0, 3, 5, 1, 4]
        slot_ids = torch.tensor(slots, device=DEVICE, dtype=torch.long)
        lengths = torch.tensor(lens, device=DEVICE, dtype=torch.long)
        x = torch.randn(n * width, 2, 64, device=DEVICE, dtype=torch.bfloat16)
        ids = torch.arange(n * width, device=DEVICE, dtype=torch.long) % 17
        with patch("model.stream_norm", normal), patch("batch_recurrent.stream_norm", normal):
            actual = batch(x, ids, slot_ids, lengths)
            refs, outputs = [], []
            for row, count in enumerate(lens):
                p.reset()
                row_out = [p(x[row * width + t:row * width + t + 1], ids[row * width + t:row * width + t + 1]) for t in range(count)]
                refs.append((p.prev.clone(), p.conv.history.clone()))
                row_out += [torch.zeros(1, 2, 64, device=DEVICE, dtype=x.dtype) for _ in range(width - count)]
                outputs.extend(row_out)
            torch.testing.assert_close(actual.float(), torch.cat(outputs).float(), rtol=0.02, atol=0.01)
            for row, slot in enumerate(slots):
                assert torch.equal(batch.prev[slot], refs[row][0])
                torch.testing.assert_close(batch.history[slot].float(), refs[row][1].float(), rtol=0, atol=0.001)
            next_x = torch.randn(n, 2, 64, device=DEVICE, dtype=x.dtype)
            next_ids = torch.arange(n, device=DEVICE, dtype=torch.long) + 2
            actual = batch(next_x, next_ids, slot_ids)
            expected = []
            for row in range(n):
                p.prev.copy_(refs[row][0]); p.conv.history.copy_(refs[row][1])
                expected.append(p(next_x[row:row+1], next_ids[row:row+1]))
            torch.testing.assert_close(actual.float(), torch.cat(expected).float(), rtol=0.02, atol=0.01)
            batch.clear(slots[0])
            assert torch.all(batch.prev[slots[0]] == p.eos)
            assert torch.count_nonzero(batch.history[slots[0]]) == 0


if __name__ == "__main__":
    unittest.main()
