"""Short draft proposals never change the verifier's vocabulary."""
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F


class DraftSpeed(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0),
                         "requires Thor")
    def test_strided_kv_and_query_rotation(self):
        from draft_ring import rotate
        from attention import norm, rotary

        torch.manual_seed(111)
        weight = torch.randn(128, device="cuda", dtype=torch.bfloat16)
        for n in range(9, 17):
            phase = torch.rand(n, 1, 64, device="cuda") * 131072
            angles = (phase.cos().bfloat16(), phase.sin().bfloat16())
            kv = torch.randn(n, 4, 128, device="cuda", dtype=weight.dtype)
            query = torch.randn(8, 16, 128, device="cuda", dtype=weight.dtype)
            for x in (kv[:, :2], query):
                tail = tuple(a[-len(x):] for a in angles)
                expected = rotary(norm(x, weight, 1.e-6), tail)
                self.assertTrue(torch.equal(rotate(x, weight, tail, 1.e-6), expected))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0),
                         "requires Thor")
    def test_direct_ring_attention_wrap_padding_and_graph(self):
        from draft_ring import attend
        from draft_speed import folded_attention

        with torch.cuda.stream(torch.cuda.Stream()):
            torch.manual_seed(112)
            q = torch.randn(8, 16, 128, device="cuda", dtype=torch.bfloat16)
            k, v = torch.randn(2, 2055, 2, 128, device=q.device, dtype=q.dtype)
            offset = torch.arange(2055, device=q.device) - 2047
            distance = torch.arange(8, device=q.device)[:, None] - offset
            causal = (distance >= 0) & (distance < 2048)
            view = offset.remainder(len(k))
            mask = causal.clone()
            attend(q, k, v, view, mask)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = attend(q, k, v, view, mask)
            for pos in (0, 3, 2047, 2054, 2057, 131072):
                absolute = offset + pos
                view.copy_(absolute.clamp_min(0) % len(k))
                mask.copy_(causal & (absolute >= 0))
                q.normal_()
                graph.replay()
                ref = folded_attention(q, k[view], v[view], mask)
                torch.testing.assert_close(result, ref, rtol=.01, atol=.003)

    def test_tile_limits_and_first_uncached_id(self):
        from draft_speed import RecentTable
        table = torch.arange(64)[:, None], torch.ones(64)
        for b, s in ((0, 16), (16, 0), (17, 16), (16, 17), (48, 32)):
            with self.subTest(b=b, s=s), self.assertRaises(ValueError):
                RecentTable(table, b, s)
        full = RecentTable(table, 48, 16)
        self.assertEqual(full.ids.tolist(), list(range(64)))
        c = RecentTable(table, 16, 16)
        self.assertIn(48, c.seen)
        c.observe([16, 16, 18, 19, 20, 21, 22])
        self.assertEqual(c.ids[16:19].tolist(), [16, 18, 19])
        c.reset()
        self.assertIn(48, c.seen)
        self.assertNotIn(16, c.seen)

    def test_ring_wrap_reset_and_storage(self):
        from draft_speed import RecentTable
        w = torch.arange(80)[:, None].expand(-1, 4).contiguous()
        s = torch.arange(80).float()
        cache = RecentTable((w, s), 16, 16)
        ptrs = [x.data_ptr() for x in (*cache.extra, cache.ids)]
        cache.observe([0, 3, 32, 32, 33, 40])
        self.assertEqual(cache.ids[16:19].tolist(), [32, 33, 40])
        cache.observe(list(range(41, 58)))
        self.assertEqual(set(cache.ids[16:].tolist()), set(range(42, 58)))
        for x, full in zip(cache.extra, (w, s)):
            self.assertTrue(torch.equal(x, full.index_select(0, cache.ids[16:])))
        cache.reset()
        self.assertEqual(cache.ids.tolist(), list(range(16)) + list(range(64, 80)))
        self.assertEqual(ptrs, [x.data_ptr() for x in (*cache.extra, cache.ids)])
        self.assertTrue(torch.equal(cache.extra[0], w[-16:]))
        self.assertTrue(torch.equal(s, torch.arange(80).float()))

    def test_local_scores_map_back_to_full_vocabulary(self):
        from draft_speed import RecentTable
        w = torch.arange(160).float()[:, None]
        c = RecentTable((w, w[:, 0]), 64, 16)
        c.observe([91, 123, 80])
        x = torch.ones(3, 1)
        def scores(api, q, scale, table):
            return q @ table[0].T
        with patch("draft_speed.int8_scores", scores):
            ids = c.shortlist(None, x, x)
        self.assertEqual(ids.shape, (3, 64))
        self.assertEqual(ids[0].tolist(), sorted(c.ids.tolist(), reverse=True)[:64])

    def test_grouped_sliding_mask_and_heads(self):
        from draft_speed import folded_attention
        torch.manual_seed(8)
        q = torch.randn(8, 16, 128)
        k, v = torch.randn(2, 31, 2, 128)
        mask = torch.arange(31)[None] <= torch.arange(8)[:, None] + 23
        mask[:, :4] = False
        out = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
                                             attn_mask=mask, enable_gqa=True)
        torch.testing.assert_close(folded_attention(q, k, v, mask), out.transpose(0, 1).reshape(8, -1))

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA graphs")
    def test_graph_uses_current_request_rows(self):
        from draft_speed import RecentTable

        with torch.cuda.stream(torch.cuda.Stream()):
            w = torch.arange(2048, device="cuda").view(128, 16).to(torch.int8)
            s = torch.rand(128, device="cuda")
            c = RecentTable((w, s), 64, 16)
            c.observe([91, 123, 80])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = tuple(t.clone() for t in (c.ids, *c.extra))
            for tokens in ([117, 92, 83], [109] * 8, range(64, 128), []):
                c.reset()
                c.observe(tokens)
                graph.replay()
                self.assertTrue(torch.equal(result[0], c.ids))
                for actual, src in zip(result[1:], (w, s)):
                    self.assertTrue(torch.equal(actual, src.index_select(0, c.ids[64:])))
