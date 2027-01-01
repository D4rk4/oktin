"""CPU checks for compact dispatch and the general indexed-attention path."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from attention import Attention


class QSAGeometry(unittest.TestCase):
    def check_output_gate(self, device, heads, dim):
        a = Attention.__new__(Attention)
        a.h, a.d, a.k = heads, dim, 1
        a.api = SimpleNamespace(short_qsa=True, thor=False)
        a.gains = [None]
        a.inp = a.proj = a.tiles = a.fp8_out = None
        a.parts = [2 * heads * dim, dim, dim, dim, dim]
        a._rotate = lambda q, *_: q
        a._store_kv = lambda *_: None
        a._index = lambda *_: ()
        # The gate is interleaved with Q. Unrelated K/V and index columns
        # after each token must not be read as the next token's gate.
        n = 3
        ids = torch.arange(n, device=device)
        packed = torch.zeros((n, sum(a.parts)), dtype=torch.bfloat16, device=device)
        gate = packed[:, :a.parts[0]].view(n, heads, 2 * dim)[:, :, dim:]
        gate.copy_(torch.linspace(-2, 2, gate.numel(), device=device).view_as(gate))
        y = torch.full((n, heads * dim), 1.75, dtype=packed.dtype, device=device)
        a._sparse = lambda *_: y
        expected = (y.float() * gate.float().sigmoid().reshape_as(y)).bfloat16()
        rounded = y * gate.sigmoid().reshape_as(y)
        self.assertFalse(torch.equal(expected, rounded))
        with patch("attention.project", return_value=packed), \
                patch("attention.output_projection", side_effect=lambda _, x, *args: x):
            self.assertTrue(torch.equal(a(packed, ids, None, n), expected))
            a.api.short_qsa = False
            self.assertTrue(torch.equal(a(packed, ids, None, n), rounded))

    def test_output_gate(self):
        self.check_output_gate("cpu", 9, 8)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_output_gate_cuda(self):
        for heads in (16, 24):
            self.check_output_gate("cuda", heads, 256)

    def test_compact_geometry(self):
        a = Attention.__new__(Attention)
        a.api = SimpleNamespace(fast_qsa=True)
        a.keys = range(131072)
        a.d, a.r, a.budget, a.i, a.j = 256, 4, 2048, 4, 128
        for a.h, a.k in ((16, 2), (24, 2), (15, 3), (17, 1)):
            self.assertTrue(a._can_compact(512))
            self.assertTrue(a._can_compact(4096))
        a.h, a.k = 24, 2
        for field, value in (("d", 128), ("r", 8), ("budget", 1024), ("i", 8), ("j", 64),
                             ("k", 5), ("k", 0), ("h", 0), ("keys", range(1048577))):
            with self.subTest(field=field, value=value):
                old = getattr(a, field)
                setattr(a, field, value)
                self.assertFalse(a._can_compact(512))
                setattr(a, field, old)
        for n in (1, 511, 4097):
            self.assertFalse(a._can_compact(n))
        a.api.short_qsa = True
        for n in (1, 8, 9, 103, 511, 512, 4096):
            self.assertTrue(a._can_compact(n))
        for n in (0, 4097):
            self.assertFalse(a._can_compact(n))
        a.api.fast_qsa = False
        self.assertFalse(a._can_compact(1))
        self.assertFalse(a._can_compact(512))

    def test_general_index_and_sparse_attention(self):
        a = Attention.__new__(Attention)
        a.h, a.k, a.d = 9, 3, 8
        a.r, a.budget, a.i, a.j = 3, 6, 2, 4
        unexpected = Mock(side_effect=AssertionError("incompatible specialized kernel"))
        a.api = SimpleNamespace(thor=True, bulk=True, fast_index=True, qk_prep=True,
                                fused_topk=unexpected, oktin_q4_index=unexpected,
                                oktin_q4_qsa=unexpected, verify_qsa=unexpected)
        a.positions = SimpleNamespace(ids=torch.arange(16))
        a.pool = torch.zeros(4, a.j)
        a.pool[:, 0] = torch.tensor([2., 1., 3., 10.])
        a.gains = [None] * 4
        a._rotate = lambda x, *args, **kw: x
        pos = torch.tensor([0, 3, 8, 9, 10, 11])
        a._append_groups = lambda *_: (torch.arange(a.r), (pos + 1) // a.r)
        iq = torch.ones(len(pos), a.i * a.j)
        rows, valid = a._index(iq, None, pos, None, 12)
        # Group 1 loses to 0 and 2, then group 3 closes and displaces 0.
        expected = [[0], [0, 1, 2, 3], [0, 1, 2, 6, 7, 8], [0, 1, 2, 6, 7, 8, 9],
                    [0, 1, 2, 6, 7, 8, 9, 10], [6, 7, 8, 9, 10, 11]]
        a.keys = torch.zeros(12, a.k, a.d)
        a.values = torch.arange(a.keys.numel()).float().view_as(a.keys)
        out = a._sparse(torch.ones(len(pos), a.h, a.d), rows, valid).view(-1, a.h, a.d)
        for t, ids in enumerate(expected):
            self.assertEqual(sorted(rows[t, valid[t]].tolist()), ids)
            ref = a.values[ids].mean(0).repeat_interleave(a.h // a.k, dim=0)
            torch.testing.assert_close(out[t], ref)
        unexpected.assert_not_called()


if __name__ == "__main__":
    unittest.main()
