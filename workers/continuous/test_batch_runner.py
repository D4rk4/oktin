"""Contract tests for the platform-neutral paged step runner."""

import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, "requires PyTorch")
class FakeBatch(unittest.TestCase):
    def make(self):
        from batch_runner import BatchRunner

        self.calls = []
        self.cleared = []

        def forward(ids, positions, slots, tables, lengths):
            self.calls.append(
                (
                    ids.tolist(),
                    positions.tolist(),
                    slots.tolist(),
                    lengths.tolist() if lengths is not None else None,
                )
            )
            if lengths is not None:
                rows = ids.reshape(len(slots), -1)
                ids = rows[torch.arange(len(slots)), lengths - 1]
            return torch.nn.functional.one_hot((ids + 1) % 64, 64).float()

        runner = BatchRunner(
            16, 65, 16, forward, lambda slot, pages: self.cleared.append((slot, pages.tolist())), device="cpu"
        )
        return runner

    def test_batch_16_uses_one_forward_per_phase(self):
        r = self.make()
        slots = list(range(16))[::-1]
        prompts = [[1] * (i % 5) + [i] for i in slots]
        self.assertEqual(r.prefill(prompts, slots), [i + 1 for i in slots])
        self.assertEqual(r.decode(slots, [len(p) for p in prompts], slots), [i + 1 for i in slots])
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[0][3], [len(p) for p in prompts])
        self.assertEqual(self.calls[1][2], slots)
        self.assertIsNone(self.calls[1][3])
        for i in slots:
            r.release(i)
            r.release(i)
        self.assertEqual(len(self.cleared), 16)
        self.assertEqual(len(r.pool.free), 80)

    def test_late_admission_and_page_boundary(self):
        r = self.make()
        self.assertEqual(r.prefill([[7] * 16], [3]), [8])
        r.prefill([[1, 2]], [7])
        r.decode([8, 3], [16, 2], [3, 7])
        self.assertEqual(len(r.pool.rows[3]), 2)
        with self.assertRaises(ValueError):
            r.decode([1, 1], [17, 3], [3, 3])
        r.release(3)
        self.assertEqual(r.prefill([[31]], [3]), [32])
        self.assertEqual(r.decode([4], [3], [7]), [5])
        self.assertEqual(r.pool.cached[3], 1)
        self.assertEqual(r.pool.cached[7], 4)


if __name__ == "__main__":
    unittest.main()
