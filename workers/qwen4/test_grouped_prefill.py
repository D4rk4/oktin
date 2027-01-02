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

        model = SimpleNamespace(
            api=SimpleNamespace(thor=True),
            layers=[],
            embed=torch.zeros(1),
            positions=SimpleNamespace(ids=torch.arange(2048)),
            c=SimpleNamespace(context=2048, indexer_budget=2048),
            mixer=lambda x: (x, None),
            head=None,
        )
        batch = BatchModel(model, 4, False)
        seen = []

        def run(ids, pos, slots, tables, lengths, layout):
            seen.append((slots.tolist(), lengths.tolist(), int(pos[0])))
            return torch.stack((ids, pos + 1), dim=-1)

        batch._layers = run
        lengths = [128, 37, 259, 256]
        slots = [3, 0, 2, 1]
        with (
            patch("batch_model.prefill", side_effect=AssertionError("serial prefill")),
            patch("batch_model.project", side_effect=lambda api, x, head: x),
        ):
            scores = batch.prefill_logits([[s] * n for s, n in zip(slots, lengths)], slots)
        self.assertEqual(
            seen, [([3, 2, 1], [128] * 3, 0), ([0], [37], 0), ([2, 1], [128] * 2, 128), ([2], [3], 256)]
        )
        self.assertEqual(scores.tolist(), [[s, n] for s, n in zip(slots, lengths)])
        self.assertEqual(batch.pool.cached, [37, 256, 259, 128])
        for slot in slots:
            batch.release(slot)
        with self.assertRaises(ValueError):
            batch.prefill_logits([[1] * 128, [1]], [1, 1])
        self.assertEqual(len(seen), 4)

    def test_absolute_causal_mask_and_history_after_reordering(self):
        from batch_attention import PromptLayout

        device = "cuda" if torch.cuda.is_available() else "cpu"
        slots = torch.tensor([2, 0], device=device)
        tables = torch.randperm(30, device=device).int().view(3, 10)
        banks = [torch.full((30, 16, 2, 64), float("nan"), device=device) for _ in range(2)]
        old = [torch.randn(2, 128, 2, 64, device=device) for _ in banks]
        for bank, rows in zip(banks, old):
            bank[tables[slots, :8].long()] = rows.view(2, 8, 16, 2, 64)
        pos = torch.arange(128, 145, device=device).repeat(2)
        layout = PromptLayout((17, 1), pos, slots, tables, 16, 128)
        q = torch.randn(34, 4, 64, device=device)
        kv = [torch.randn(34, 2, 64, device=device) for _ in banks]
        out = layout.attention(q, *kv, torch.zeros_like(q), *banks)
        for i, n in enumerate((17, 1)):
            section = slice(i * 17, i * 17 + n)
            history = [torch.cat((prev[i], cur[section])).transpose(0, 1)[None] for prev, cur in zip(old, kv)]
            causal = torch.arange(128 + n, device=device)[None, :] <= pos[section, None]
            ref = F.scaled_dot_product_attention(
                q[section].transpose(0, 1)[None], *history, attn_mask=causal, enable_gqa=True
            )
            torch.testing.assert_close(out[section], ref[0].transpose(0, 1) * 0.5, atol=1e-5, rtol=1e-4)
        self.assertEqual(banks[0].isfinite().sum().item(), (256 + 18) * 128)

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

    def test_packed_gdn_reads_and_updates_only_active_slots(self):
        from batch_recurrent import BatchDelta
        import gate_math

        layer = object.__new__(BatchDelta)
        layer.state = torch.arange(5 * 2 * 4 * 4).view(5, 2, 4, 4).float()
        slots = torch.tensor([4, 1, 3])
        width = 128
        data = torch.arange(3 * width * 2 * 4).view(-1, 2, 4).float()
        before = layer.state.clone()

        def chunk(q, k, v, g, beta, *, initial_state, output_final_state):
            self.assertTrue(output_final_state)
            self.assertTrue(torch.equal(initial_state, before[slots]))
            self.assertEqual(q.shape, (1, 384, 2, 4))
            return v, initial_state + 2

        def prepare(qkv, a, b, *args):
            return qkv, qkv, qkv, a, b

        layer.attn = SimpleNamespace(fla=(prepare, chunk), a_log=None, dt_bias=None, hk=2, dk=4, dv=4)
        with patch.object(gate_math, "cute_chunk", chunk):
            out = layer._chunk(data, data[..., 0], data[..., 1], slots, width)
        self.assertTrue(torch.equal(out, data))
        before[slots] += 2
        self.assertTrue(torch.equal(layer.state, before))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cute_metadata_separates_equal_total_token_counts(self):
        try:
            import vllm.model_executor.layers.mamba.ops.gdn_chunk_cutedsl  # noqa: F401
        except ImportError:
            self.skipTest("requires CuTe chunk metadata")
        from gate_math import _chunk_metadata

        for n, count in ((128, 4), (256, 2), (512, 1), (128, 4)):
            lengths, _, offsets = _chunk_metadata(n, torch.device("cuda"), count)
            self.assertEqual(lengths.tolist(), [n * i for i in range(count + 1)])
            self.assertEqual(offsets.tolist(), [n // 64 * i for i in range(count + 1)])
