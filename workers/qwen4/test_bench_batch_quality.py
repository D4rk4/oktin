"""Quality comparison must allow both decoders to follow their own choices."""

from types import SimpleNamespace
import unittest

from bench_batch_quality import compare_ids, concurrent, workloads


class QualityCheck(unittest.TestCase):
    def test_unequal_lengths_and_token_mismatch(self):
        self.assertEqual(compare_ids([1], [1, 2])["first_mismatch"], 1)
        self.assertEqual(compare_ids([1, 3], [1, 2])["first_mismatch"], 1)
        self.assertTrue(compare_ids([4, 3], [4, 3])["exact"])

    def test_decode_uses_own_history_after_slot_finishes(self):
        seen, released = [], []

        def decode(tokens, positions, slots):
            seen.append((tokens, positions, slots))
            return [5, 6] if len(slots) == 2 else [7]

        batch = SimpleNamespace(
            prefill_requests=lambda *args: [2, 99, 4], decode=decode, release=released.append
        )
        self.assertEqual(
            concurrent(batch, [[3], [4], [3, 4]], [2, 3, 3], {99}, [3, 1, 2]), [[2, 5], [99], [4, 6, 7]]
        )
        self.assertEqual(seen, [([2, 4], [1, 2], [3, 2]), ([6], [3], [2])])
        self.assertEqual(released, [1, 3, 2])

    def test_fixed_groups_have_independent_answers(self):
        groups = list(workloads())
        self.assertEqual([len(g) for g in groups], [4] * 4)
        self.assertEqual(sum(r[3] is not None for group in groups for r in group), 12)
        self.assertEqual(len({r[3] for r in groups[1]}), 4)
