"""Direct paged attention parity on real CUDA; no model checkpoint required."""
import importlib.util
import math
import unittest
from types import SimpleNamespace

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

HAS_CUDA = (torch is not None and torch.cuda.is_available()
            and importlib.util.find_spec("triton") is not None)


class FakeAttention:
    """Dense PR145 geometry with nonzero, deterministic Q/K/gate projections."""
    def __init__(self):
        from attention import Attention
        self._inputs = Attention._inputs.__get__(self)
        self._rotate = Attention._rotate.__get__(self)
        self._head_norm = Attention._head_norm.__get__(self)
        self.h, self.k, self.d = 16, 2, 256
        self.c = SimpleNamespace(rms_norm_eps=1e-6, context=2048)
        self.budget = 2048
        self.api = SimpleNamespace(thor=False)
        self.parts = (8192, 512, 512, 1, 1)
        self.inp = (torch.randn(sum(self.parts), 64, device="cuda", dtype=torch.bfloat16) * 0.08).contiguous()
        self.proj = (torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16) * 0.025).contiguous()
        self.tiles = self.fp8_out = None
        self.gains = [torch.rand(256, device="cuda") * 0.5 + 0.75 for _ in range(2)]
        self.keys = torch.zeros(1, 2, 256, device="cuda", dtype=torch.bfloat16)
        self.values = torch.zeros_like(self.keys)


def angles(positions, *, wide=False):
    freq = torch.exp(-torch.arange(32, device="cuda", dtype=torch.float32) * (math.log(10000) / 32))
    phase = positions.float()[:, None, None] * freq
    result = phase.cos().bfloat16(), phase.sin().bfloat16()
    return tuple(x.float() for x in result) if wide else result


def projected(attn, x, cs):
    from attention import norm, rotary
    count = len(x)
    qg, k, v = F.linear(x, attn.inp[:sum(attn.parts[:3])]).split(attn.parts[:3], -1)
    q, gate = qg.view(count, 16, 512).chunk(2, -1)
    q = rotary(norm(q, attn.gains[0], attn.c.rms_norm_eps), cs)
    k = rotary(norm(k.view(count, 2, 256), attn.gains[1], attn.c.rms_norm_eps), cs)
    return q, gate, k, v.view(count, 2, 256)


def dense_oracle(attn, batch, x, positions, slots, tables, lengths=None):
    """Read private physical pages only in the test oracle, then use dense SDPA."""
    cs = angles(positions, wide=batch._test_wide)
    q, gate, _, _ = projected(attn, x, cs)
    b = len(slots)
    steps = len(x) // b
    positions_cpu = positions.cpu().tolist()
    slots_cpu = slots.cpu().tolist()
    lens = [steps] * b if lengths is None else lengths.cpu().tolist()
    answer = torch.zeros(len(x), 64, device="cuda", dtype=torch.bfloat16)
    for i, (slot, count) in enumerate(zip(slots_cpu, lens)):
        if count == 0:
            continue
        start = i * steps
        pos = positions_cpu[start:start + count]
        end = max(pos) + 1
        pages = tables[slot, :math.ceil(end / batch.block_size)].long()
        key = batch.keys.index_select(0, pages).reshape(-1, 2, 256)[:end].transpose(0, 1)[None]
        val = batch.values.index_select(0, pages).reshape(-1, 2, 256)[:end].transpose(0, 1)[None]
        query = q[start:start + count].transpose(0, 1)[None]
        causal = torch.arange(end, device="cuda")[None, :] <= positions[start:start + count, None]
        out = F.scaled_dot_product_attention(query, key, val, attn_mask=causal, enable_gqa=True)
        mixed = out[0].transpose(0, 1).reshape(count, -1) * gate[start:start + count].reshape(count, -1).sigmoid()
        answer[start:start + count] = F.linear(mixed, attn.proj)
    return answer


def assert_parity(case, actual, expected, row_mask=None):
    if row_mask is not None:
        actual, expected = actual[row_mask], expected[row_mask]
    actual, expected = actual.float(), expected.float()
    case.assertTrue(torch.isfinite(actual).all().item())
    case.assertGreater(expected.norm().item(), 1e-4)
    error = (actual - expected).norm() / expected.norm().clamp_min(1e-12)
    case.assertLess(error.item(), 0.015, f"relative error {error.item()}")
    torch.testing.assert_close(actual, expected, rtol=0.06, atol=0.025)


class HostMetadataTests(unittest.TestCase):
    """Check Qwen-specific metadata without requiring a CUDA runtime."""

    def test_qwen_angle_shapes(self):
        import sys
        import types
        from pathlib import Path
        from unittest.mock import patch

        fake_torch = types.ModuleType("torch")
        for name in ("bfloat16", "float32", "long", "int32"):
            setattr(fake_torch, name, object())
        attention = types.ModuleType("attention")
        attention.norm = attention.rotary = lambda *args: None
        generic = types.ModuleType("paged_gqa")
        generic.PagedGQA = object
        projections = types.ModuleType("projections")
        projections.prompt_linear = projections.output_projection = lambda *args: None
        weights = types.ModuleType("weights")
        weights.project = lambda *args: None
        modules = {"torch": fake_torch, "attention": attention, "continuous.paged_gqa": generic,
                   "projections": projections, "weights": weights}
        spec = importlib.util.spec_from_file_location("_batch_attention_host", Path(__file__).with_name("batch_attention.py"))
        mod = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(mod)

        class Meta:
            def __init__(self, shape, dtype):
                self.shape, self.dtype, self.device = shape, dtype, "cuda:0"
                self.ndim = len(shape)
            def __len__(self):
                return self.shape[0]
            def is_contiguous(self):
                return True

        batch = mod.BatchAttention.__new__(mod.BatchAttention)
        batch.keys = Meta((1, 16, 2, 256), fake_torch.bfloat16)
        batch.paged = SimpleNamespace(_metadata=lambda n, *args: (2, n // 2, 2048))
        x = Meta((6, 64), fake_torch.bfloat16)
        angle = Meta((6, 1, 32), fake_torch.float32)
        self.assertEqual(batch._check(x, (angle, angle), None, None, None, None), (2, 3))
        with self.assertRaisesRegex(ValueError, "angles"):
            batch._check(x, (angle, Meta((6, 1, 31), fake_torch.float32)), None, None, None, None)
        with self.assertRaisesRegex(ValueError, "angles"):
            batch._check(x, (angle, Meta((6, 1, 32), fake_torch.bfloat16)), None, None, None, None)


@unittest.skipUnless(HAS_CUDA, "requires CUDA, PyTorch and Triton")
class PagedAttentionTests(unittest.TestCase):
    def setUp(self):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from batch_attention import BatchAttention
        torch.manual_seed(1103)
        self.attn = FakeAttention()
        self.count = 16 * 128
        self.batch = BatchAttention(self.attn, num_pages=self.count, block_size=16)
        # Every slot owns a disjoint, highly fragmented and non-monotone page table.
        self.tables = torch.randperm(self.count, device="cuda", dtype=torch.int64).to(torch.int32).reshape(16, 128).contiguous()
        self.batch._test_wide = False

    def test_serial_cache_transfer_and_sdpa_buckets(self):
        from batch_model import SerialPrefillBatch
        ids = torch.arange(2048, device="cuda")
        adapter = SimpleNamespace(pool=SimpleNamespace(block=16),
                                  model=SimpleNamespace(positions=SimpleNamespace(ids=ids)))
        slots = torch.tensor([7, 2], device="cuda")
        for end in (512, 513, 1025, 2048):
            adapter.span = 1 << (end - 1).bit_length()
            positions = torch.tensor([end - 1, 17], device="cuda")
            tables = self.tables.clone()
            for slot, length in ((7, end - 1), (2, 17)):
                pages = tables[slot]
                pages[length // 16 + 1:] = -1
                physical = pages[ids[:length] // 16].long() * 16 + ids[:length] % 16
                self.attn.keys = torch.randn(length, 2, 256, device="cuda", dtype=torch.bfloat16)
                self.attn.values = torch.randn_like(self.attn.keys)
                self.batch.save(physical)
                for bank, source in ((self.batch.keys, self.attn.keys), (self.batch.values, self.attn.values)):
                    torch.testing.assert_close(bank.flatten(0, 1)[physical], source)
            mapping = SerialPrefillBatch._mapping(adapter, positions, slots, tables)
            x = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16)
            actual = self.batch(x, angles(positions), positions, slots, tables, mapping=mapping)
            assert_parity(self, actual, dense_oracle(self.attn, self.batch, x, positions, slots, tables))

    def test_fragmented_decode_b16_and_context_limit(self):
        self.batch.keys.copy_(torch.randn_like(self.batch.keys) * 0.4)
        self.batch.values.copy_(torch.randn_like(self.batch.values) * 0.4)
        slots = torch.tensor([15, 3, 10, 0, 9, 2, 14, 7, 4, 12, 1, 13, 5, 11, 6, 8], device="cuda")
        positions = torch.tensor([0, 1, 15, 16, 17, 31, 32, 63, 87, 127, 191, 255, 511, 1023, 1535, 2047], device="cuda")
        x = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16)
        cs = angles(positions)
        _, _, key, value = projected(self.attn, x, cs)
        self.assertGreater(key.float().abs().max().item(), 0.1)
        actual = self.batch(x, cs, positions, slots, self.tables)
        expected = dense_oracle(self.attn, self.batch, x, positions, slots, self.tables)
        assert_parity(self, actual, expected)
        page = self.tables[slots, positions // 16].long()
        offset = positions % 16
        torch.testing.assert_close(self.batch.keys[page, offset].float(), key.float(), rtol=0, atol=0)
        torch.testing.assert_close(self.batch.values[page, offset].float(), value.float(), rtol=0, atol=0)

    def test_grouped_right_padded_prefill_is_causal_and_isolated(self):
        count, steps = 3, 19
        slots = torch.tensor([9, 0, 14], device="cuda")
        lengths = torch.tensor([19, 7, 13], device="cuda")
        positions = torch.arange(steps, device="cuda").repeat(count)
        x = torch.randn(count * steps, 64, device="cuda", dtype=torch.bfloat16)
        for i, length in enumerate((19, 7, 13)):
            # Padding aliases logical position zero and must not overwrite live KV.
            positions[i * steps + length:(i + 1) * steps] = 0
            x[i * steps + length:(i + 1) * steps] = float("nan")
        self.batch._test_wide = True
        cs = angles(positions, wide=True)
        _, _, key, value = projected(self.attn, x, cs)
        actual = self.batch(x, cs, positions, slots, self.tables, lengths)
        expected = dense_oracle(self.attn, self.batch, x, positions, slots, self.tables, lengths)
        mask = torch.arange(steps, device="cuda")[None, :] < lengths[:, None]
        assert_parity(self, actual, expected, mask.flatten())
        rows = torch.arange(count * steps, device="cuda")[mask.flatten()]
        seq = rows // steps
        page = self.tables[slots[seq], positions[rows] // 16].long()
        offset = positions[rows] % 16
        torch.testing.assert_close(self.batch.keys[page, offset].float(), key[rows].float(), rtol=0, atol=0)
        torch.testing.assert_close(self.batch.values[page, offset].float(), value[rows].float(), rtol=0, atol=0)

    def test_clear_pages_and_cuda_graph_replay(self):
        self.batch.keys.copy_(torch.randn_like(self.batch.keys))
        self.batch.values.copy_(torch.randn_like(self.batch.values))
        pages = self.tables[torch.tensor([2, 11], device="cuda"), torch.tensor([3, 7], device="cuda")].long()
        keep = self.tables[5, 1].long()
        before = self.batch.keys[keep].clone(), self.batch.values[keep].clone()
        self.batch.clear(pages)
        self.assertEqual(torch.count_nonzero(self.batch.keys[pages]).item(), 0)
        self.assertEqual(torch.count_nonzero(self.batch.values[pages]).item(), 0)
        self.assertTrue(torch.equal(self.batch.keys[keep], before[0]))
        self.assertTrue(torch.equal(self.batch.values[keep], before[1]))
        # Replays consume changed positions and reordered slots without host synchronization.
        x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
        pos = torch.tensor([12, 17, 25, 30], device="cuda")
        slots = torch.tensor([1, 4, 9, 14], device="cuda")
        cs = angles(pos)
        self.batch(x, cs, pos, slots, self.tables)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self.batch(x, cs, pos, slots, self.tables)
        slots.copy_(torch.tensor([14, 1, 4, 9], device="cuda"))
        pos.copy_(torch.tensor([11, 22, 33, 40], device="cuda"))
        new_angles = angles(pos)
        cs[0].copy_(new_angles[0]); cs[1].copy_(new_angles[1])
        graph.replay()
        assert_parity(self, out, dense_oracle(self.attn, self.batch, x, pos, slots, self.tables))


if __name__ == "__main__":
    unittest.main()
