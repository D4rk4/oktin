"""Regression checks for serial rounding, padding and prompt order in grouped prefill."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from model import MoE, prompt_linear
from batch_validate import compare


class PromptProjectionTests(unittest.TestCase):
    def test_padding_does_not_change_live_projection_shapes(self):
        lengths = (3, 37, 49, 41)
        x = torch.randn(4, 49, 32)
        for row, n in zip(x, lengths):
            row[n:] = float("nan")
        for outputs, minimum in ((256, 8), (1, 8), (1024, 1)):
            w = torch.randn(outputs, 32)
            with patch.object(F, "linear", wraps=F.linear) as projection:
                result = prompt_linear(x.flatten(0, 1), w, lengths, minimum)
            self.assertEqual(
                [len(c.args[0]) for c in projection.call_args_list], [max(n, minimum) for n in lengths]
            )
            for row, n, got in zip(x, lengths, result.split(49)):
                live = F.pad(row[:n], (0, 0, 0, max(0, minimum - n)))
                self.assertTrue(torch.equal(got[:n], F.linear(live, w)[:n]))
                self.assertEqual(got[n:].count_nonzero().item(), 0)

    def test_shared_expert_keeps_serial_shapes_but_dispatches_once(self):
        moe = object.__new__(MoE)
        moe.cutlass = moe.align_tail = moe.prefill_io = False
        moe.has_shared = moe.split_router = moe.fp32_gates = moe.renorm = True
        moe.k = 2
        moe.router = torch.randn(17, 32)
        moe.up, moe.down = torch.randn(24, 32), torch.randn(32, 12)
        calls = []

        def experts(x, ids, probs):
            calls.append(len(x))
            return x * probs[:, :1] + ids[:, :1]

        moe.experts = experts
        lengths = (37, 41, 45, 49)
        batch = torch.randn(4, 49, 32)
        with patch("model.prompt_linear", wraps=prompt_linear) as project:
            got = moe(batch.flatten(0, 1), prompt_lengths=lengths)
        self.assertEqual(calls, [196])
        self.assertEqual([len(c.args[1]) for c in project.call_args_list], [16, 1, 24])
        for n, x, y in zip(lengths, batch, got.split(49)):
            torch.testing.assert_close(y[:n], moe(x[:n]))

    def test_probe_distinguishes_first_logits_from_following_tokens(self):
        ref = torch.tensor([[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [1.0, 0.0]]])
        got = ref.clone()
        got[0, 1] = torch.tensor([0.0, 1.0])
        comparison = compare(ref, got)
        self.assertEqual(comparison["top1_by_step"], [1, 2])
        self.assertEqual(comparison["first_logits_equal"], 1)


@unittest.skipUnless(importlib.util.find_spec("triton"), "requires Triton imports")
class GroupedPrefillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        cls.addClassCleanup(sys.path.pop, 0)

    def test_chunk_boundary_preserves_slot_order(self):
        from batch_model import BatchModel
        from continuous.batch_slots import Slots

        batch = object.__new__(BatchModel)
        batch.model = SimpleNamespace(api=SimpleNamespace(thor=True))
        batch.pool = Slots(4, 2048, 16)
        seen = []

        def run(mode, prompts, slots):
            seen.append((mode, slots))
            return torch.tensor([[len(p), slot] for p, slot in zip(prompts, slots)])

        batch._serial_logits = lambda *a: run("chunk", *a)
        batch._grouped_logits = lambda *a: run("group", *a)
        lengths = [128, 37, 131, 127]
        slots = [3, 0, 2, 1]
        scores = batch.prefill_logits([[1] * n for n in lengths], slots)
        self.assertEqual(seen, [("group", [0, 1]), ("chunk", [3, 2])])
        self.assertEqual(scores.tolist(), [[n, s] for n, s in zip(lengths, slots)])
        with self.assertRaises(ValueError):
            batch.prefill_logits([[1] * 128, [1]], [1, 1])
        self.assertEqual(len(seen), 2)

    def test_grouped_sdpa_and_private_page_writes(self):
        from batch_attention import PromptLayout

        device = "cuda" if torch.cuda.is_available() else "cpu"
        lengths = (37, 41, 45, 49)
        width = max(lengths)
        slots = torch.tensor([2, 0, 3, 1], device=device)
        positions = torch.arange(width, device=device).repeat(4)
        tables = torch.randperm(16, device=device).int().view(4, 4)
        for slot, n in zip(slots, lengths):
            tables[slot, (n + 15) // 16 :] = -1
        layout = PromptLayout(lengths, positions, slots, tables, 16)

        def rows(h):
            return torch.randn(4 * width, h, 256, device=device, dtype=torch.bfloat16)

        q, k, v, gate = rows(16), rows(2), rows(2), rows(16)
        keys = torch.full((16, 16, 2, 256), float("nan"), device=device, dtype=k.dtype)
        values = torch.full_like(keys, float("nan"))
        got = layout.attention(q, k, v, gate, keys, values)
        for i, n in enumerate(lengths):
            live = slice(i * width, i * width + n)
            ids = positions[:n]
            dest = tables[slots[i], ids // 16].long() * 16 + ids % 16
            for bank, source in ((keys, k), (values, v)):
                self.assertTrue(torch.equal(bank.flatten(0, 1)[dest], source[live]))
            ref = F.scaled_dot_product_attention(
                *(t[live].transpose(0, 1)[None] for t in (q, k, v)),
                attn_mask=ids[None, :] <= ids[:, None],
                enable_gqa=True,
            )
            result = ref[0].transpose(0, 1) * gate[live].sigmoid()
            torch.testing.assert_close(got[live], result, rtol=0.01, atol=0.008)
        self.assertEqual(keys.isfinite().sum().item(), sum(lengths) * 2 * 256)
