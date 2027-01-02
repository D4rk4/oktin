"""Indexed admission, history ownership and graph-independent lifecycle tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from batch_indexed import IndexedBatch, LongBatch, private_model
from attention import Delta


class Model:
    def __init__(self):
        self.c = SimpleNamespace(context=262144, indexer_compress_ratio=4)
        self.positions = SimpleNamespace(ids=torch.arange(262144))
        self.cache_only = True
        self.layers = []

    def reset(self):
        for layer in self.layers:
            layer.reset()


class Dense:
    def __init__(self):
        self.pool = SimpleNamespace(capacity=4, context=2048, cached=[0] * 4)
        self.pool.check = lambda *a, **k: None
        self.model = Model()
        self.capture = False

    def _extend(self, slots, ends):
        for slot, end in zip(slots, ends):
            self.pool.cached[slot] = end

    def prefill_logits(self, prompts, slots):
        for p, s in zip(prompts, slots):
            self.pool.cached[s] = len(p)
        return torch.tensor([[s, -1.0] for s in slots])

    def decode(self, tokens, positions, slots, *, logits):
        for pos, slot in zip(positions, slots):
            assert pos == self.pool.cached[slot]
            self.pool.cached[slot] += 1
        return torch.tensor([[s, -2.0] for s in slots])

    def release(self, slot):
        self.pool.cached[slot] = 0


class IndexedTests(unittest.TestCase):
    def setUp(self):
        self.batch = LongBatch(Dense(), 4096)

    def test_budget_selects_index_before_first_token_and_preserves_order(self):
        b = self.batch
        seen = []

        def panel(workers, ids, positions, limits, **kw):
            seen.append((ids.shape, limits))
            return torch.stack((ids[:, 0], ids[:, 0] + 1), 1).float()

        def decode(workers, limits, buf):
            seen.append((buf.shape, limits))
            return torch.tensor(
                [
                    [int(t), int(t) + 1] if w is not None else [int(slot), -2]
                    for t, slot, w in zip(buf[0], buf[2], workers)
                ]
            )

        with patch("batch_indexed._panel", panel), patch.object(b.indexed, "_decode_rows", decode):
            scores = b.prefill_logits([[7] * 2040, [9] * 2040, [8] * 4096], [2, 0, 3], [8, 9, 16])
            self.assertEqual(scores.tolist(), [[2, -1], [9, 10], [8, 9]])
            self.assertEqual(set(b.indexed.active), {0, 3})
            out = b.decode([20, 21, 22], [4096, 2040, 2040], [3, 2, 0], logits=True)
            self.assertEqual(out.tolist(), [[20, 21], [2, -2], [22, 23]])
            self.assertEqual(seen[-1], ((3, 3), [4097, None, 2041]))
            for s in (2, 3, 0):
                b.release(s)
            self.assertFalse(b.indexed.active)
            self.assertEqual(b.pool.cached, [0] * 4)

    def test_cache_size_order_and_release_after_reordering(self):
        batch = self.batch
        runner = batch.indexed
        initial = runner.idle[0][1]
        with patch("batch_indexed._panel", side_effect=lambda ws, *a, **kw: torch.zeros(len(ws), 3)):
            batch.prefill_requests([[1] * 2049, [2] * 4096], [3, 0], [1, 258048])
            self.assertIs(runner.active[0][1], initial)
            self.assertEqual(runner.active[3][0], 4096)
            small = runner.active[3][1]
            batch.release(3)
            batch.release(0)
            batch.prefill_requests([[1] * 2049, [2] * 4096], [0, 2], [1, 258048])
            self.assertIs(runner.active[2][1], initial)
            self.assertIs(runner.active[0][1], small)
            batch.release(2)
            batch.release(0)

    def test_changed_slot_order_has_a_distinct_graph_key(self):
        b = self.batch
        b.indexed.capture = True
        with (
            patch("batch_indexed._panel", return_value=torch.zeros(2, 3)),
            patch.object(b.indexed, "_decode_rows", return_value=torch.zeros(2, 3)) as forward,
        ):
            b.prefill_requests([[1] * 4096, [2] * 4096], [3, 0], [12, 12])
            b.decode([1, 2], [4096, 4096], [3, 0])
            b.decode([2, 1], [4097, 4097], [0, 3])
            self.assertEqual(forward.call_count, 2)
            self.assertEqual([key[1] for key in b.indexed.graphs], [(3, 0), (0, 3)])
            self.assertEqual([key[2] for key in b.indexed.graphs], [(8192, 8192)] * 2)
            b.release(3)
            b.release(0)

    def test_limit_and_chunk_schedule(self):
        b = self.batch
        calls = []

        def panel(workers, ids, positions, limits, **kw):
            calls.append((tuple(ids.shape), limits[0], kw["cache_only"]))
            return torch.zeros(len(workers), 3)

        with patch("batch_indexed._panel", panel):
            b.prefill_logits([[1] * 262143, [2] * 262143], [3, 0], [1, 1])
            self.assertEqual(calls[0], ((2, 4096), 4096, True))
            self.assertEqual(len(calls), 64)
            self.assertEqual(calls[-1], ((2, 4095), 262143, False))
            with self.assertRaises(ValueError):
                b.prefill_logits([[1] * 262143], [2], [2])
            with self.assertRaises(ValueError):
                b.prefill_logits([[1]], [3], [1])
            with self.assertRaises(ValueError):
                b.decode([0], [3], [3])
            self.assertEqual(len(calls), 64)

    def test_duplicate_slot_and_bad_chunk(self):
        with self.assertRaises(ValueError):
            self.batch.prefill_logits([[1], [2]], [3, 3], [2, 4096])
        for chunk in (0, 15, 4097):
            with self.assertRaises(ValueError):
                IndexedBatch(Dense(), chunk)

    def test_mutable_cache_is_private_and_reset_on_release(self):
        model = Model()
        a = SimpleNamespace(
            r=4,
            j=3,
            keys=torch.ones(64, 2, 3),
            values=torch.ones(64, 2, 3),
            pool=torch.ones(17, 3),
            raw=torch.ones(68, 3),
            columns=torch.ones(3, 128),
            inp=torch.ones(3, 3),
        )
        d = object.__new__(Delta)
        d.conv = SimpleNamespace(history=torch.ones(3, 2))
        d.state = torch.ones(2, 2)
        ple = SimpleNamespace(prev=torch.ones(2), conv=SimpleNamespace(history=torch.ones(4, 2)))
        model.layers = [SimpleNamespace(attn=a, ple=ple), SimpleNamespace(attn=d, ple=None)]
        clone = private_model(model, 32)
        self.assertIs(clone.layers[0].attn.inp, a.inp)
        self.assertIs(clone.positions, model.positions)
        c = clone.layers[0].attn
        self.assertEqual(len(c.keys), 32)
        for name in ("keys", "values", "raw", "pool", "columns"):
            self.assertFalse(getattr(c, name).any())
            self.assertTrue(getattr(a, name).all())
        clone.layers[0].ple.prev.zero_()
        self.assertTrue(ple.prev.all())
        for t in (
            clone.layers[0].ple.conv.history,
            clone.layers[1].attn.state,
            clone.layers[1].attn.conv.history,
        ):
            self.assertFalse(t.any())
        for layer in clone.layers:
            layer.reset = lambda: None
        for t in (c.keys, c.values, c.raw, c.pool, c.columns):
            t.fill_(1)
        self.batch.indexed.active[2] = (32, clone, 32, 32)
        self.batch.release(2)
        for t in (c.keys, c.values, c.raw[:32], c.pool[:8], c.columns[:, :8]):
            self.assertFalse(t.any())
