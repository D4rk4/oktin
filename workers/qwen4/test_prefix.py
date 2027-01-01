"""Prefix snapshots and long-context verification without a CUDA dependency."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from prefill import PrefixCache, prefill
from speculative import Greedy
from test_speculative import Draft, Target


class IndexedTarget(Target):
    def __init__(self):
        super().__init__()
        self.c = SimpleNamespace(context=2048, indexer_budget=8)
        self.positions.ids = torch.arange(self.c.context)
        self.kv = torch.zeros(self.c.context, dtype=torch.long)
        self.history = torch.zeros(1, dtype=torch.long)
        self.visits = []
        self.failure = None

    def prefix_states(self):
        yield self.state
        yield self.history

    def reset(self):
        super().reset()
        self.history.zero_()

    def __call__(self, ids, pos, limit, indexed, layers=None, verify=False, rewind=None):
        start = int(pos[0])
        self.visits.append((start, len(ids), limit, indexed))
        assert torch.equal(self.history, self.state)
        assert int(self.state) == int(self.kv[:start].sum() % 17)
        self.kv[start:start + len(ids)] = ids
        if start == self.failure:
            raise RuntimeError("interrupted prefill")
        values = (ids.cumsum(0) + self.state) % 17
        old = self.state.clone()
        self.state.copy_(values[-1:])
        self.history.copy_(self.state)
        if rewind is not None:
            def rewind_history(n):
                self.history.copy_((old + ids[:n].sum()) % 17)
                self.state.copy_(self.history)
            rewind.append(rewind_history)
        if layers is None:
            return values[-1:]
        return (values if verify else values[-1:]), values[:, None].clone()


class Sliding(Draft):
    indexed = True
    window = 6
    limit = 2048

    def reset(self):
        self.seen = None

    def propose(self, hidden, ids, start):
        if self.seen is None:
            assert len(ids) == self.window - 1
            self.seen = start
            self.first = (start, hidden.clone(), ids.clone())
        return super().propose(hidden, ids, start)


class PrefixTest(unittest.TestCase):
    def setUp(self):
        self.model = IndexedTarget()
        self.cache = PrefixCache()
        self.prompt = list(range(1, 21))

    def run_prompt(self, prompt, tenant="tenant", indexed=True, draft=None):
        result, hidden = prefill(self.model, prompt, 4, indexed, draft, self.cache, tenant)
        self.assertEqual(int(result), sum(prompt) % 17)
        if draft:
            expected = (torch.tensor(prompt).cumsum(0) % 17)[1-draft.window:]
            torch.testing.assert_close(hidden.flatten(), expected)
        return self.cache.hit

    def test_dead_outputs_exclude_both_snapshots_and_draft_window(self):
        class ShortTail(IndexedTarget):
            cache_only = True

            def __call__(self, *args, kv_only=False, **kwargs):
                result = super().__call__(*args, **kwargs)
                if kv_only:
                    skipped.append(args[2])
                    return None
                return result

        skipped = []
        self.model = ShortTail()
        self.run_prompt(self.prompt, draft=Sliding(1))
        # Boundary 16 needs features 11..15, so chunks ending at 12 and 16 survive.
        self.assertEqual(skipped, [4, 8])
        self.assertEqual(self.run_prompt(self.prompt, draft=Sliding(1)), 20)
        self.assertEqual(self.run_prompt(self.prompt[:16], draft=Sliding(1)), 16)
        self.assertEqual(self.run_prompt(self.prompt[:17], draft=Sliding(1)), 16)
        self.assertEqual(skipped, [4, 8])
        self.run_prompt(self.prompt, tenant="new")
        self.assertEqual(skipped[2:], [4, 8, 12])
        self.assertEqual([p.end for p in self.cache.points], [16, 20])
        # A chunk ending exactly at the left edge contributes no draft rows.
        draft = Sliding(1)
        draft.window = 5
        skipped.clear()
        self.run_prompt(self.prompt, tenant="edge", draft=draft)
        self.assertEqual(skipped, [4, 8, 12])
        skipped.clear()
        self.run_prompt(self.prompt, indexed=False, draft=draft)
        self.assertEqual(skipped, [])

    def test_exact_aligned_tail_and_rejection(self):
        draft = Sliding(1)
        self.assertEqual(self.run_prompt(self.prompt, draft=draft), 0)
        self.model.state.fill_(999)
        self.model.history.fill_(17)
        self.assertEqual(self.run_prompt(self.prompt, draft=draft), 20)
        changed = self.prompt[:-1] + [4, 8, 1]
        self.assertEqual(self.run_prompt(changed, draft=draft), 16)
        self.assertEqual(self.run_prompt(changed, draft=draft), len(changed))
        self.assertEqual(self.run_prompt(changed + [5], draft=draft), 20)
        self.assertEqual(self.run_prompt([5] + changed[1:], draft=draft), 0)

    def test_common_document_survives_question_changes_and_truncation(self):
        draft = Sliding(1)
        p = self.prompt
        for seq, expected in ((p, 0), (p, 20), (p[:-1] + [4, 8, 2], 16),
                              (p[:-1] + [4, 8, 3], 20), (p, 16), (p[:-4], 16),
                              (p + [3, 5], 16)):
            self.assertEqual(self.run_prompt(seq, draft=draft), expected)
            self.assertLessEqual(len(self.cache.points), 3)
            for point in self.cache.points:
                self.assertLessEqual(len(point.hidden), draft.window - 1)

    def test_large_prefill_retains_a_fine_grained_tail(self):
        # The large GEMM chunk must not also be the minimum replay length.
        draft = Sliding(1)
        p = list(range(1024))
        for prompt, expected in ((p, 0), (p, 1024), (p[:-3] + [4] * 19, 896),
                                 (p[:-3] + [4] * 18 + [5], 1024), (p, 896)):
            result, hidden = prefill(self.model, prompt, 512, True, draft, self.cache, "t")
            self.assertEqual(self.cache.hit, expected)
            self.assertEqual(int(result), sum(prompt) % 17)
            correct = (torch.tensor(prompt).cumsum(0) % 17)[1-draft.window:]
            torch.testing.assert_close(hidden.flatten(), correct)
            self.assertLessEqual(len(self.cache.points), 3)
        self.assertIn((512, 384, 896, True), self.model.visits)

    def test_bulk_restart_preserves_cold_execution_shapes(self):
        # Even two chunks that both end on a 128-token boundary can differ
        # numerically. A warm call must have the same shapes as cold.
        prompt = list(range(1536))
        for old, new in ((1024, 1040), (768, 1024), (896, 1100), (900, 1025),
                         (1100, 1024), (1040, 1040), (1024, 1536)):
            cache = PrefixCache(True)
            self.model.visits.clear()
            prefill(self.model, prompt[:old], 512, True, cache=cache)
            previous = list(self.model.visits)
            self.model.visits.clear()
            prefill(self.model, prompt[:new], 512, True, cache=cache)
            warm = [v for v in previous if v[2] <= cache.hit] + self.model.visits
            self.model.visits.clear()
            prefill(self.model, prompt[:new], 512, True, cache=PrefixCache(True))
            self.assertEqual(self.model.visits, warm, (old, new, cache.hit))

    def test_scope_and_abort(self):
        self.assertEqual(self.run_prompt(self.prompt), 0)
        self.assertEqual(self.run_prompt(self.prompt), 20)
        self.assertEqual(self.run_prompt(self.prompt, tenant="other"), 0)
        for _ in range(2):
            self.assertEqual(self.run_prompt(self.prompt, tenant=None), 0)
        self.assertEqual(self.run_prompt(self.prompt), 0)
        self.assertEqual(self.run_prompt(self.prompt, indexed=False), 0)
        self.model.failure = 4
        with self.assertRaises(RuntimeError):
            self.run_prompt([8] * 20, indexed=False)
        self.model.failure = None
        self.assertEqual(self.run_prompt(self.prompt, indexed=False), 0)
        self.assertEqual(self.run_prompt(self.prompt, indexed=False, draft=Sliding(0)), 0)

    def test_requires_standard_and_permission(self):
        for mode in ("strict", "ephemeral", "unknown", "standard"):
            for allow in ("0", "1"):
                env = {"OKTIN_ZDR_MODE": mode, "OKTIN_ALLOW_PREFIX_CACHE": allow}
                with patch.dict(os.environ, env, clear=True):
                    self.assertEqual(PrefixCache.from_environment() is not None,
                                     mode == "standard" and allow == "1")
        self.cache = PrefixCache(single_tenant=True)
        self.assertEqual(self.run_prompt(self.prompt, tenant=None), 0)
        self.assertEqual(self.run_prompt(self.prompt, tenant=None), 20)

    def test_decode_crosses_bucket_rejects_and_restarts(self):
        prompt = [4] * 511
        for rejected in range(4):
            draft = Sliding(rejected)
            engine = Greedy(self.model, draft, graph=False)
            expected = [sum(prompt) * 2**i % 17 for i in range(19)]
            for size in (3, 19, 19):
                self.model.visits.clear()
                stream = engine.generate(prompt, 19, 4, indexed=True, cache=self.cache, tenant="a")
                actual = [next(stream) for _ in range(size)]
                stream.close()
                self.assertEqual(actual, expected[:size])
                self.assertEqual(draft.first[0], 506)
                self.assertTrue(all(indexed for _, _, _, indexed in self.model.visits))
                self.assertIn((511, 1, 512, True), self.model.visits)
                self.assertTrue(engine.draft_tokens >= engine.accepted_tokens)
            self.assertEqual(self.cache.hit, 511)


if __name__ == "__main__":
    unittest.main()
