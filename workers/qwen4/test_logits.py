import unittest
from types import SimpleNamespace

import torch

from bench_isolate import matches
from bench_logits import compare, relative, replay
from bench_reference import attach, collect


class TeacherTest(unittest.TestCase):
    def setUp(self):
        self.ref = torch.tensor([[2., 0., 1.], [1., 4., 0.], [0., 1., 2.]])
        self.teacher = [0, 1, 2]

    def test_constant_offset(self):
        result = compare(self.ref, self.ref + 4, self.teacher)
        self.assertEqual(result["matches"], 3)
        self.assertIsNone(result["first"])
        self.assertAlmostEqual(result["kl"], 0., places=6)
        self.assertAlmostEqual(result["centered_rmse"], 0.)
        self.assertAlmostEqual(result["raw_rmse"], 4.)
        x = self.ref[:, :2]
        self.assertEqual(compare(x, x, [0, 1, 1])["top_k"], 2)

    def test_matched_rows_for_head_replay(self):
        x = self.ref[:2]
        self.assertEqual(matches(x, x + 1), 2)
        self.assertEqual(matches(x, x.flip(1)), 1)
        for bad in (x[:1], x[:, :-1], x[0]):
            with self.assertRaises(ValueError):
                matches(x, bad)
        with self.assertRaises(ValueError):
            matches(x[0], x[0])

    def test_first_disagreement_and_rank(self):
        logits = self.ref.clone()
        logits[1] = torch.tensor([2., 1., 4.])
        result = compare(self.ref, logits, self.teacher)
        self.assertEqual(result["matches"], 2)
        self.assertEqual(result["first"]["position"], 1)
        self.assertEqual(result["first"]["teacher_rank"], 3)
        self.assertEqual(result["first"]["teacher_margin"], 4.)
        self.assertEqual(result["first"]["candidate_margin"], -3.)
        self.assertGreater(result["kl"], 0.)

    def test_metrics_over_vocab_not_over_time(self):
        x = torch.tensor([[2., 0., 1., 3., 4., 5.], [4., 6., 5., 3., 2., 1.]])
        y = torch.tensor([[0., 1., 2., 3., 4., 5.], [7., 8., 10., 9., 5., 6.]])
        stats = compare(x, y, [5, 1])
        self.assertEqual(stats["matches"], 1)
        self.assertEqual(stats["top_k"], 5)
        self.assertAlmostEqual(stats["overlap"], .8)
        self.assertEqual(stats["first"]["teacher_margin"], 1.)
        self.assertEqual(stats["first"]["candidate_margin"], -2.)
        p, q = x.double().softmax(1), y.double().softmax(1)
        self.assertAlmostEqual(stats["kl"], float((p * (p / q).log()).sum() / 2), places=6)
        variance = (x - y).var(dim=1, correction=0)
        self.assertAlmostEqual(stats["centered_rmse"], float(variance.mean().sqrt()), places=6)

    def test_reject_unaligned_invalid_or_masked_logits(self):
        for bad in (self.ref[:-1], self.ref[:, :-1], self.ref * float("inf"),
                    self.ref.masked_fill(self.ref == 0, -torch.inf)):
            with self.assertRaises(ValueError):
                compare(self.ref, bad, self.teacher)
        for teacher in ([], self.teacher[:-1], [1, 1, 2]):
            with self.assertRaises(ValueError):
                compare(self.ref, self.ref, teacher)
        for bad in (torch.zeros(3, 1), torch.empty(0, 3)):
            with self.assertRaises(ValueError):
                compare(bad, bad, [0] * len(bad))
        bad = self.ref.clone()
        bad[0, 1] = -torch.inf
        with self.assertRaises(ValueError):
            compare(bad, self.ref, self.teacher)

    def test_always_consume_teacher_after_wrong_top1(self):
        consumed = []

        def step(token, pos):
            consumed.append((token, pos))
            return self.ref[0]

        got = replay(self.ref[-1], 131177, self.teacher, step)
        self.assertEqual(consumed, [(0, 131177), (1, 131178)])
        self.assertEqual(got.argmax(-1).tolist(), [2, 0, 0])
        with self.assertRaises(ValueError):
            replay(self.ref[0], 10, [], step)

    def test_layer_drift_aggregates_rows_per_layer(self):
        x = torch.tensor([[[3., 4.], [1., 0.]], [[0., 0.], [0., 1.]]])
        self.assertEqual(relative(x, x * torch.tensor([[2.], [4.]])), [1., 3.])
        with self.assertRaises(ValueError):
            relative(x, x[0])
        with self.assertRaises(ValueError):
            relative(x, x * float("inf"))

    def test_capture_is_read_only_and_resets_each_sequence(self):
        class Attention(torch.nn.Module):
            def forward(self, *, hidden_states):
                return hidden_states + 1

        class Head(torch.nn.Module):
            def forward(self, weight, hidden):
                return hidden @ weight

        layer = SimpleNamespace(linear_attn=Attention(), mlp=torch.nn.Identity())
        lm = SimpleNamespace(model=SimpleNamespace(layers=[layer]), logits_processor=Head())
        model = SimpleNamespace(language_model=lm)
        self.assertEqual(attach(model), 1)
        hidden = layer.mlp(layer.linear_attn(hidden_states=self.ref))
        logits = lm.logits_processor(torch.eye(3), hidden)
        expected = self.ref + 1
        torch.testing.assert_close(logits, expected)
        logits.zero_()
        hidden.zero_()
        data = collect(model)
        self.assertEqual(set(data), {"attn_in", "attn_out", "mlp_in", "mlp_out", "head", "logits"})
        for key, value in data.items():
            torch.testing.assert_close(value, (self.ref if key == "attn_in" else expected)[-1:])
        self.assertEqual(collect(model), {})
        lm.screened_head = object()
        with self.assertRaises(ValueError):
            attach(lm)
