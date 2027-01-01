"""Small deterministic target with deliberately wrong draft tokens."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from attention import append_history
from dflash import confident_prefix
from model import select_experts
from speculative import Greedy, dense_limit, indexed_limit, load_draft


class Target:
    def __init__(self):
        self.c = SimpleNamespace(context=32, indexer_budget=32)
        self.positions = SimpleNamespace(ids=torch.arange(32))
        self.state = torch.zeros(1, dtype=torch.long)
        self.calls = 0

    def delta_states(self):
        yield self.state

    def reset(self):
        self.state.zero_()

    def __call__(self, ids, pos, limit, indexed, layers, verify, rewind=None):
        assert not indexed and torch.equal(pos, self.positions.ids[pos[0]:pos[0]+len(ids)])
        self.calls += 1
        values = (ids.cumsum(0) + self.state) % 17
        self.state.copy_(values[-1:])
        if rewind is not None:
            rewind.append(lambda n: self.state.add_(ids[:n].sum()).remainder_(17))
        hidden = values[:, None].clone()
        return (values if verify else values[-1:]), hidden


class Draft:
    width = 3
    layers = (1,)

    def __init__(self, reject):
        self.reject = reject
        self.seen = self.blocks = 0

    def propose(self, hidden, ids, start):
        assert self.seen == start and len(hidden) == len(ids)
        self.seen += len(ids)
        self.blocks += 1
        assert ids[-1] == hidden[-1, 0]
        proposal = [int(ids[-1]) * 2**i % 17 for i in range(1, self.width+1)]
        if self.reject < self.width:
            proposal[self.reject] = 100
        return torch.tensor(proposal)


class RoutingTest(unittest.TestCase):
    def test_routing_keeps_checkpoint_precision_and_optional_normalization(self):
        logits = torch.tensor([[10., 10.01, 7., 1.], [3., 2., 4., 1.]], dtype=torch.bfloat16)
        self.assertEqual(logits[0, 0], logits[0, 1])
        for renorm in (False, True):
            probs, ids = select_experts(logits, 2, renorm)
            self.assertEqual(ids[0].sort().values.tolist(), [0, 1])
            self.assertEqual(ids[1].tolist(), [2, 0])
            expected = logits.double().softmax(-1).gather(1, ids)
            if renorm:
                expected /= expected.sum(-1, keepdim=True)
            torch.testing.assert_close(probs, expected.float())


class GreedyTest(unittest.TestCase):
    def test_off_does_not_open_any_weights(self):
        self.assertIsNone(load_draft("off", None, None, None))
        with self.assertRaises(ValueError):
            load_draft("other", None, None, None)

    def test_greedy_target_wins_and_recurrent_state_discards_rejected_suffix(self):
        limits = (1, 2, 15, 23)
        for reject in range(4):
            model, draft = Target(), Draft(reject)
            engine = Greedy(model, draft, graph=False)
            for limit in limits:
                draft.seen = 0
                expected = [10 * (2**i) % 17 for i in range(limit)]
                actual = list(engine.generate([1, 2, 3, 4], limit, chunk=3))
                self.assertEqual(expected, actual, (limit, reject))
                self.assertEqual(model.state.item(), actual[-1])
            # Two prompt chunks per request and exactly one target pass per block.
            # A final lone anchor needs target logits but no draft.
            width = reject + 1
            targets = sum((limit - 1 + width - 1) // width for limit in limits)
            proposals = sum((max(0, limit - 2) + width - 1) // width for limit in limits)
            self.assertEqual(2 * len(limits) + targets, model.calls)
            self.assertEqual(proposals, draft.blocks)

    def test_draft_confidence_truncates_only_the_suffix(self):
        tokens = torch.arange(7)
        for probabilities, count in (([1.] * 7, 7), ([.5] * 7, 2), ([.01] + [1.] * 6, 1)):
            kept = confident_prefix(tokens, torch.tensor(probabilities))
            self.assertEqual(kept.tolist(), tokens[:count].tolist())

        # Include the boundary itself and drop only strictly less likely suffixes.
        kept = confident_prefix(tokens, torch.tensor([.5, .5, .8, 1., 1., 1., 1.]), cutoff=.25)
        self.assertEqual(kept.tolist(), [0, 1])

    @patch.dict("os.environ", OKTIN_Q4_SHORT_BUCKET="0")
    def test_long_indexed_graphs_share_the_anchor_bucket(self):
        for end, expected in ((256, 256), (4097, 8192), (131072, 131072),
                              (131073, 163840), (163840, 163840), (163841, 196608),
                              (196609, 229376), (229377, 262144), (262145, 327680)):
            limit = indexed_limit(end, 524288)
            self.assertEqual(limit, expected)
            self.assertEqual(indexed_limit(end, end), end)
            self.assertEqual(indexed_limit(min(limit, end + 7), 524288), limit)
        self.assertEqual(indexed_limit(131073, 150001), 150001)

    @patch.dict("os.environ", OKTIN_Q4_SHORT_BUCKET="1")
    def test_short_first_bucket_shares_one_span_for_each_graph_width(self):
        for start in (131072, 262144):
            last = start + start // 32
            capacity = 2 * start
            limits = (last, *(start + i * start // 4 for i in range(1, 5)))
            prev = start
            for bound in limits:
                for n in range(1, 9):
                    self.assertEqual(indexed_limit(prev + n, capacity), bound)
                    self.assertEqual(indexed_limit(bound + 1 - n, capacity), bound)
                    self.assertEqual(indexed_limit(prev + n, prev + n), prev + n)
                prev = bound
            self.assertEqual(indexed_limit(start, capacity), start)
        self.assertEqual(indexed_limit(4097, 8192), 8192)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0),
                         "requires Thor")
    def test_short_bucket_keeps_index_scores_and_tied_group_order(self):
        from attention import Attention
        torch.manual_seed(337)
        attn = Attention.__new__(Attention)
        attn.api = SimpleNamespace(bulk=True)
        attn.r, attn.i, attn.j, attn.budget = 4, 4, 128, 2048
        attn.positions = SimpleNamespace(ids=torch.arange(40960, device="cuda"))
        attn.pool = torch.randn(40960, 128, device="cuda", dtype=torch.bfloat16).float()
        for n in range(1, 9):
            q = torch.randn(n, 4, 128, device="cuda", dtype=torch.bfloat16)
            end = (131073 + torch.arange(n, device=q.device)) // 4
            for query in (q, torch.zeros_like(q)):
                self.assertTrue(torch.equal(attn._scores(query, 33792),
                                            attn._scores(query, 40960)[:, :33792]))
                self.assertTrue(torch.equal(attn._select(query, end, 33792),
                                            attn._select(query, end, 40960)))

    def test_dense_graph_capacity_matches_decode_and_handles_crossings(self):
        for end, expected in ((7, 512), (512, 512), (513, 1024), (1025, 2048)):
            self.assertEqual(dense_limit(end, 2048), expected)
        self.assertEqual(dense_limit(31, 32), 32)

    def test_replay_advances_once_per_block_and_resets_after_cancellation(self):
        class CompactTarget(Target):
            def __init__(self):
                super().__init__()
                self.api = SimpleNamespace(thor=True, oktin_q4_gdn_replay=True)
                self.c.linear_num_value_heads = self.c.linear_num_key_heads = 1
                self.c.linear_key_head_dim = self.c.linear_value_head_dim = 1
                self.controls = []

            def __call__(self, *args, rewind=None):
                if rewind is not None:
                    self.controls.append(rewind.replay.control.tolist())
                return super().__call__(*args, rewind=rewind)

        target, draft = CompactTarget(), Draft(1)
        engine = Greedy(target, draft, graph=False)
        self.assertFalse(engine.states)
        self.assertEqual(engine.replay.records[target.state.data_ptr()].shape, (2, 7, 3))
        # Two accepted inputs, followed by cancellation before the next proposal.
        partial = engine.generate([1, 2], 9, 8)
        next(partial)
        next(partial)
        partial.close()
        self.assertEqual(engine.replay.control.tolist(), [1, 2])
        draft.seen = 0
        target.controls.clear()
        list(engine.generate([1, 2], 4, 8))
        self.assertEqual(target.controls, [[0, 0], [1, 2]])
        self.assertEqual(engine.replay.control.tolist(), [0, 1])

    def test_proposal_stays_in_the_anchors_dense_bucket(self):
        for boundary in (512, 1024):
            target = Target()
            target.c.context = target.c.indexer_budget = 2048
            target.positions.ids = torch.arange(2048)
            engine = Greedy(target, Draft(3), graph=False)
            for before in (1, 2, 3, 4):
                target.reset()
                _, _, ids = engine._verify(torch.tensor([1, 1, 2, 4]), boundary - before)
                self.assertEqual(ids, [1, 2, 4, 8][:before])
                self.assertEqual(target.state.item(), ids[-1])

    def test_one_remaining_token_skips_draft(self):
        target, draft = Target(), Draft(0)
        actual = list(Greedy(target, draft, graph=False).generate([3, 5], 2, chunk=3))
        self.assertEqual([8, 16], actual)
        self.assertEqual(0, draft.blocks)
        self.assertEqual(2, target.calls)

    def test_repeated_drafts_reject_at_every_offset(self):
        for reject in range(8):
            model, draft = Target(), Draft(reject)
            draft.width = 7
            engine = Greedy(model, draft, graph=False)
            for limit in range(2, 20):
                draft.seen = 0
                expected = [10 * (2**i) % 17 for i in range(limit)]
                self.assertEqual(expected, list(engine.generate([1, 2, 3, 4], limit, chunk=4)))
                self.assertEqual(model.state.item(), expected[-1])

    def test_partial_history_handles_short_and_long_prefixes(self):
        rows = torch.arange(8) + 10
        for width in (0, 2, 6):
            history = torch.arange(width)
            rewind = []
            append_history(history, rows, rewind)
            for n in (1, 3, 7):
                rewind[0](n)
                expected = torch.cat((torch.arange(width), rows[:n]))[n:]
                self.assertTrue(torch.equal(history, expected))


if __name__ == "__main__":
    unittest.main()
