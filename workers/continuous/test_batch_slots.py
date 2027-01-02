"""Model-independent slot ownership tests. No CUDA runtime required."""

import unittest

from batch_slots import Slots


class TestPages(unittest.TestCase):
    def test_fragmentation_release_and_context(self):
        slots = Slots(16, 33, 16)
        lengths = [1, 15, 16, 17] * 4
        slots.check(list(range(16)), lengths, new=True)
        for i, length in enumerate(lengths):
            slots.extend(i, length)
        ids = [p for row in slots.rows for p in row]
        self.assertEqual(len(ids), 20)
        self.assertEqual(len(set(ids)), len(ids))
        self.assertNotEqual(slots.rows[3][0] + 1, slots.rows[3][1])
        old = slots.rows[2][:]
        self.assertEqual(slots.extend(2, 17)[0], 1)
        self.assertEqual(slots.rows[2][0], old[0])
        slots.check([2], [17], new=False)
        with self.assertRaises(ValueError):
            slots.check([2], [17], new=True)
        with self.assertRaises(ValueError):
            slots.check([2], [18], new=False)
        for i in range(16):
            slots.release(i)
            self.assertEqual(slots.release(i), [])
        self.assertEqual(len(set(slots.free)), 48)
        self.assertEqual(slots.num_pages, 55)

    def test_reject_invalid_controls_before_writes(self):
        p = Slots(16, 64, 16)
        for indices, sizes in [
            ([], []),
            ([1], [0]),
            ([4, 4], [1, 1]),
            ([-1], [1]),
            ([16], [1]),
            ([1], [64]),
            ([0], []),
            ([0], [65]),
        ]:
            with self.assertRaises(ValueError):
                p.check(indices, sizes, new=True)
        self.assertEqual(len(p.free), 64)
        self.assertEqual(p.padded([1, 2, 3]), [1, 2, 3, 16])
        self.assertEqual(p.padded(list(range(16))), list(range(16)))


if __name__ == "__main__":
    unittest.main()
