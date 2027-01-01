"""Short-block commit must match the prefix selected by the target."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from attention import append_history
from speculative import Greedy, _DeviceCommit, _Replay


def replay(device):
    c = SimpleNamespace(linear_num_value_heads=1, linear_value_head_dim=1,
                        linear_num_key_heads=1, linear_key_head_dim=1)
    model = SimpleNamespace(c=c, positions=SimpleNamespace(ids=torch.arange(16, device=device)),
                            delta_states=lambda: ())
    return _Replay(model)


class CommitTest(unittest.TestCase):
    def test_all_prefixes_preserve_mixed_histories(self):
        state = replay("cpu")
        for width in range(1, 9):
            ids = torch.arange(width) + 10
            for accepted in range(1, width + 1):
                predicted = ids + 1
                predicted[accepted - 1] = -1
                rewind = _DeviceCommit(state)
                checks = []
                for n, channels, dtype in ((0, 1, torch.long), (2, 1, torch.int32),
                                           (3, 16, torch.bfloat16), (9, 16, torch.bfloat16)):
                    rows = ids if channels == 1 else ids[:, None].repeat(1, channels).to(dtype)
                    history = torch.arange(n * channels).to(dtype).view(n, channels)
                    if channels == 1:
                        history = history.flatten()
                    before = history.clone()
                    padded = append_history(history, rows, rewind)
                    self.assertTrue(torch.equal(before, history))
                    self.assertTrue(torch.equal(torch.cat((before, rows)), padded))
                    checks.append((history, padded[accepted:accepted + n].to(dtype)))
                old_bank = state.control[0].item()
                rewind.commit(ids, predicted)
                self.assertEqual(rewind.packet.tolist(), [accepted, *predicted.tolist()])
                self.assertEqual(state.control.tolist(), [old_bank ^ 1, accepted])
                for actual, expected in checks:
                    self.assertTrue(torch.equal(actual, expected))
                self.assertFalse(rewind)

    @patch.dict("os.environ", OKTIN_Q4_GRAPH_COMMIT="1")
    def test_verify_uses_only_target_decisions_and_flips_once(self):
        class Target:
            api = SimpleNamespace(thor=True, oktin_q4_gdn_replay=True)
            c = SimpleNamespace(context=32, indexer_budget=32, linear_num_value_heads=1,
                                linear_value_head_dim=1, linear_num_key_heads=1, linear_key_head_dim=1)
            positions = SimpleNamespace(ids=torch.arange(32))
            history = torch.tensor([1, 2])

            def delta_states(self):
                return ()

            def __call__(self, ids, *args, rewind):
                append_history(self.history, ids, rewind)
                return ids + 1, ids[:, None]

        draft = SimpleNamespace(width=7, layers=(1,), propose=None)
        engine = Greedy(Target(), draft, graph=False)
        # Reuse the production verification logic without a CUDA graph on CPU.
        engine.device_commit = True
        for i, n in enumerate((2, 1, 8, 3, 5, 7, 4, 6)):
            ids = torch.arange(8) + 10
            ids[n:] += 100
            old = engine.target.history.clone()
            shifted, hidden, actual = engine._verify(ids, 4)
            self.assertEqual(actual, (ids[:n] + 1).tolist())
            self.assertEqual(actual, shifted.tolist())
            self.assertEqual(ids[:n].tolist(), hidden.flatten().tolist())
            self.assertEqual(engine.replay.control.tolist(), [1 - i % 2, n])
            self.assertEqual(engine.target.history.tolist(), torch.cat((old, ids[:n]))[-2:].tolist())
        self.assertEqual(engine.accepted_tokens, 28)
        self.assertEqual(engine.draft_tokens, 56)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph replay requires a GPU")
    def test_graph_replay_changes_prefix_without_recapture(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            state = replay("cuda")
            ids = torch.arange(8, device="cuda")
            predicted = ids + 1
            rows = ids[:, None].expand(8, 8192).bfloat16()
            history = rows.new_zeros((3, 8192))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                rewind = _DeviceCommit(state)
                append_history(history, rows, rewind)
                rewind.commit(ids, predicted)
            for i, n in enumerate((8, 1, 3, 2, 6, 4, 7, 5)):
                predicted.copy_(ids + 1)
                predicted[n - 1] = -1
                expected = torch.cat((history, rows[:n]))[-3:]
                graph.replay()
                self.assertEqual(rewind.packet[0].item(), n)
                self.assertEqual(state.control.tolist(), [1 - i % 2, n])
                self.assertTrue(torch.equal(history, expected))
