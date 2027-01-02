"""Standalone segmented kernels: no Qwen4 model or checkpoint imports."""
import importlib.util
import math
import unittest
from unittest.mock import patch

if not all(importlib.util.find_spec(m) for m in ("torch", "triton")):
    raise unittest.SkipTest("requires PyTorch and Triton")

import torch
import torch.nn.functional as F

import segmented

DEVICE = "cuda"


def conv_reference(x, history, weights, step, slots, lengths, time):
    result = torch.zeros_like(x)
    hist = history.clone()
    for row, (slot, count) in enumerate(zip(slots, lengths)):
        h = hist[slot].clone()
        for t in range(count):
            v = x[row * time + t]
            padded = torch.cat((h, v[None]))
            result[row * time + t] = F.silu((padded[::step].float() * weights.float()).sum(0)).to(x.dtype)
            h = padded[1:]
        hist[slot] = h
    return result, hist


def delta_reference(qkv, decay, beta, state, slots, lengths, time, hk, hv, dk, dv):
    state = state.clone()
    out = qkv.new_zeros((len(qkv), hv, dv))
    for row, (slot, count) in enumerate(zip(slots, lengths)):
        for t in range(count):
            token = row * time + t
            q, k, v = qkv[token].float().split((hk * dk, hk * dk, hv * dv))
            q = q.view(hk, dk); k = k.view(hk, dk); v = v.view(hv, dv)
            q = (q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(hv // hk, 0) / math.sqrt(dk)
            k = (k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(hv // hk, 0)
            s = state[slot] * decay[token, :, None, None]
            residual = v - (s * k[:, None, :]).sum(-1)
            s = s + (beta[token, :, None] * residual)[:, :, None] * k[:, None, :]
            state[slot] = s
            out[token] = (s * q[:, None, :]).sum(-1).to(qkv.dtype)
    return out, state


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class SegmentedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(127)

    def test_convolution_dilation_padding_sparse_and_graph(self):
        batch, time, width, step = 3, 5, 64, 3
        slots = torch.tensor([6, 1, 7], device=DEVICE, dtype=torch.long)
        lengths = torch.tensor([5, 2, 0], device=DEVICE, dtype=torch.long)
        x = torch.randn(batch * time, width, device=DEVICE, dtype=torch.bfloat16)
        weights = torch.randn(4, width, device=DEVICE, dtype=x.dtype) * 0.1
        initial = torch.randn(9, 9, width, device=DEVICE, dtype=x.dtype) * 0.1
        history = initial.clone()
        expected, expected_history = conv_reference(x, initial, weights, step, [6, 1, 7], [5, 2, 0], time)
        out = segmented.conv(x, history, weights, step, slots, lengths, batch, time)
        torch.testing.assert_close(out.float(), expected.float(), rtol=0.02, atol=0.001)
        assert torch.equal(history, expected_history)
        history.copy_(initial)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = segmented.conv(x, history, weights, step, slots, lengths, batch, time)
        graph.replay()
        torch.testing.assert_close(graph_out.float(), expected.float(), rtol=0.02, atol=0.001)
        assert torch.equal(history, expected_history)
        history.copy_(initial)
        slots.copy_(torch.tensor([7, 6, 1], device=DEVICE))
        lengths.copy_(torch.tensor([1, 0, 4], device=DEVICE))
        expected, expected_history = conv_reference(x, initial, weights, step, [7, 6, 1], [1, 0, 4], time)
        graph.replay()
        torch.testing.assert_close(graph_out.float(), expected.float(), rtol=0.02, atol=0.001)
        assert torch.equal(history, expected_history)

    def test_gdn_segmented_native_and_triton_against_reference(self):
        batch, time, hk, hv, dk, dv = 3, 4, 2, 4, 64, 16
        slots = torch.tensor([6, 1, 7], device=DEVICE, dtype=torch.long)
        lengths = torch.tensor([4, 2, 0], device=DEVICE, dtype=torch.long)
        qkv = torch.randn(batch * time, 2 * hk * dk + hv * dv, device=DEVICE, dtype=torch.bfloat16) * 0.2
        decay = torch.rand(batch * time, hv, device=DEVICE) * 0.4 + 0.5
        beta = torch.rand(batch * time, hv, device=DEVICE)
        initial = torch.randn(9, hv, dv, dk, device=DEVICE) * 0.01
        expected, expected_state = delta_reference(qkv, decay, beta, initial, [6, 1, 7], [4, 2, 0], time, hk, hv, dk, dv)
        for force_triton in (True, False):
            state = initial.clone()
            if force_triton:
                with patch("segmented._native_gdn", return_value=None):
                    out = segmented.gated_delta(qkv, decay, beta, state, slots, lengths, batch, time, hk, hv, dk, dv)
            else:
                out = segmented.gated_delta(qkv, decay, beta, state, slots, lengths, batch, time, hk, hv, dk, dv)
            torch.testing.assert_close(out.float(), expected.float(), rtol=0.03, atol=0.003)
            torch.testing.assert_close(state, expected_state, rtol=0.003, atol=0.00005)

    def test_lexical_hash_padding_negative_and_history(self):
        batch, time, eos, ngram, per = 3, 4, 2, 3, 2
        slots_host, lengths_host = [6, 1, 7], [4, 2, 0]
        slots = torch.tensor(slots_host, device=DEVICE, dtype=torch.long)
        lengths = torch.tensor(lengths_host, device=DEVICE, dtype=torch.long)
        tokens = [4, 2, 7, 8, 3, 5, 99, 99, 1, 8, 4, 7]
        ids = torch.tensor(tokens, device=DEVICE, dtype=torch.long)
        prev = torch.full((9, 2), eos, device=DEVICE, dtype=torch.long)
        prev[6] = torch.tensor([7, 8], device=DEVICE); prev[1] = torch.tensor([2, 3], device=DEVICE)
        old = prev.cpu().tolist()
        mult_h, sizes_h, offsets_h = [1009, -1000003, 104729], [12, 13, 11, 14], [0, 12, 25, 36]
        mult = torch.tensor(mult_h, device=DEVICE); sizes = torch.tensor(sizes_h, device=DEVICE)
        offsets = torch.tensor(offsets_h, device=DEVICE)
        expected = [[0] * 4 for _ in tokens]
        for row, (slot, count) in enumerate(zip(slots_host, lengths_host)):
            h = old[slot][:]
            for t in range(count):
                token = tokens[row * time + t]
                mixed = mult_h[0] * token
                visible = True
                for i in range(1, ngram):
                    prior = h[-i]
                    visible &= prior != eos
                    mixed ^= mult_h[i] * (prior if visible else eos)
                    for j in range(per):
                        col = (i - 1) * per + j
                        expected[row * time + t][col] = mixed % sizes_h[col] + offsets_h[col]
                h = h[1:] + [token]
            old[slot] = h
        rows = segmented.lexical_rows(ids, prev, slots, lengths, batch, time, mult, sizes, offsets, ngram, per, eos)
        assert torch.equal(rows.cpu(), torch.tensor(expected))
        assert torch.equal(prev.cpu(), torch.tensor(old))


if __name__ == "__main__":
    unittest.main()
