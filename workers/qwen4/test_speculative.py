"""Small deterministic target with deliberately wrong draft tokens."""
import unittest
from types import SimpleNamespace

import torch

from attention import append_history
from dflash import confident_prefix
from model import select_experts
from speculative import Greedy, dense_limit, load_draft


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

    def test_dense_graph_capacity_matches_decode_and_handles_crossings(self):
        for end, expected in ((7, 512), (512, 512), (513, 1024), (1025, 2048)):
            self.assertEqual(dense_limit(end, 2048), expected)
        self.assertEqual(dense_limit(31, 32), 32)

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
