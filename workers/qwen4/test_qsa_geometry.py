"""CPU checks for compact dispatch and the general indexed-attention path."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from attention import Attention


class QSAGeometry(unittest.TestCase):
    def test_packed_cache_dispatch(self):
        a = Attention.__new__(Attention)
        a.api = SimpleNamespace(thor=False)
        a.k, a.d = 2, 256
        q = SimpleNamespace(dtype=torch.bfloat16, is_cuda=True)
        rows = SimpleNamespace(shape=(2, 2051), dtype=torch.long, is_contiguous=lambda: True)
        a.keys = SimpleNamespace(dtype=q.dtype, is_contiguous=lambda: True)
        a.values = SimpleNamespace(dtype=q.dtype, is_contiguous=lambda: True)
        self.assertFalse(a._can_pack_qsa(q, rows))
        a.api.pack_qsa = True
        self.assertTrue(a._can_pack_qsa(q, rows))
        for obj, field, value in ((q, "is_cuda", False), (q, "dtype", torch.float32),
                                  (a, "k", 1), (a, "d", 128), (rows, "dtype", torch.int32),
                                  (rows, "shape", (1, 2051)), (rows, "shape", (32768, 2051)),
                                  (rows, "shape", (2, 0)), (rows, "shape", (2, 65537)),
                                  (a.keys, "dtype", torch.float32), (a.values, "dtype", torch.float32)):
            with self.subTest(field=field, value=value), patch.object(obj, field, value):
                self.assertFalse(a._can_pack_qsa(q, rows))
        for tensor in (rows, a.keys, a.values):
            with patch.object(tensor, "is_contiguous", return_value=False):
                self.assertFalse(a._can_pack_qsa(q, rows))
        rows.shape = (2, 1)
        self.assertTrue(a._can_pack_qsa(q, rows))
        a.k = 3
        rows.shape = (21845, 65536)
        self.assertTrue(a._can_pack_qsa(q, rows))
        a.api.thor = True
        for n in (2, 8, 9):
            rows.shape = (n, 2051)
            self.assertEqual(a._can_pack_qsa(q, rows), n > 8)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_packed_cache_matches_sparse_fallback(self):
        try:
            import triton
        except ImportError:
            self.skipTest("Triton required")
        import fast_qsa

        rng = torch.Generator(device="cuda").manual_seed(715)
        layer = Attention.__new__(Attention)
        layer.api = SimpleNamespace(thor=False, pack_qsa=False)
        layer.k, layer.d = 2, 256

        def data(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=rng)

        layer.keys, layer.values = data(4096, 2, 256), data(4096, 2, 256)
        for h in (16, 24):
            layer.h = h
            for n in (1, 2, 32, 103):
                with self.subTest(heads=h, rows=n):
                    q = data(n, h, layer.d)
                    ids = torch.randint(0, 4096, (n, 2051), device=q.device, generator=rng)
                    valid = ids < 4000
                    ids.masked_fill_(~valid, 0)
                    ref = layer._sparse(q, ids, valid)
                    with (patch.object(layer.api, "pack_qsa", True),
                          patch.object(fast_qsa, "pack_cache", wraps=fast_qsa.pack_cache) as pack):
                        out = layer._sparse(q, ids, valid)
                        self.assertEqual(pack.call_count, 0 if n == 1 else 2)
                    self.assertTrue(torch.equal(out, ref))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_pack_cache_layout(self):
        try:
            import triton
        except ImportError:
            self.skipTest("Triton required")
        from fast_qsa import pack_cache

        rows = torch.tensor([[2, 0, 3, 0, 2], [1, 3, 2, 1, 0]], device="cuda")
        cache = torch.arange(4 * 3 * 256, device="cuda").view(4, 3, 256).bfloat16()
        ref = cache[rows].transpose(1, 2)
        for key in (False, True):
            out = pack_cache(cache, rows, key=key)
            self.assertTrue(out.is_contiguous())
            self.assertTrue(torch.equal(out, ref.transpose(-1, -2) if key else ref))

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
