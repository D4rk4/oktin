"""Standalone paged attention tests: only PyTorch and Triton are required."""
import importlib.util
import math
import unittest

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

HAS_CUDA = (torch is not None and torch.cuda.is_available()
            and importlib.util.find_spec("triton") is not None)


def dense_oracle(paged, q, positions, slots, tables, lengths=None, gate=None):
    n, _, d = q.shape
    count = len(slots)
    width = n // count
    lens = [width] * count if lengths is None else lengths.cpu().tolist()
    positions_cpu, slots_cpu = positions.cpu().tolist(), slots.cpu().tolist()
    result = torch.zeros_like(q)
    for i, (slot, active) in enumerate(zip(slots_cpu, lens)):
        if not active:
            continue
        start = i * width
        end = max(positions_cpu[start:start + active]) + 1
        pages = tables[slot, :math.ceil(end / paged.block_size)].long()
        keys = paged.keys.index_select(0, pages).reshape(-1, paged.num_kv_heads, d)[:end].transpose(0, 1)[None]
        vals = paged.values.index_select(0, pages).reshape(-1, paged.num_kv_heads, d)[:end].transpose(0, 1)[None]
        query = q[start:start + active].transpose(0, 1)[None]
        mask = torch.arange(end, device=q.device)[None, :] <= positions[start:start + active, None]
        out = F.scaled_dot_product_attention(query, keys, vals, attn_mask=mask, enable_gqa=True)[0].transpose(0, 1)
        if gate is not None:
            out = out * gate[start:start + active].sigmoid()
        result[start:start + active] = out
    return result


def assert_near(case, actual, expected, mask=None):
    if mask is not None:
        actual, expected = actual[mask], expected[mask]
    actual, expected = actual.float(), expected.float()
    case.assertTrue(torch.isfinite(actual).all().item())
    error = (actual - expected).norm() / expected.norm().clamp_min(1e-12)
    case.assertLess(error.item(), .012, f"relative error: {error.item()}")
    torch.testing.assert_close(actual, expected, rtol=.06, atol=.02)


class HostMetadataTests(unittest.TestCase):
    def test_metadata_rejects_bad_shapes_without_reading_cuda_values(self):
        import sys
        import types
        from pathlib import Path
        from unittest.mock import patch

        fake_torch = types.ModuleType("torch")
        for name in ("bfloat16", "float32", "long", "int32"):
            setattr(fake_torch, name, object())
        triton = types.ModuleType("triton")
        triton.jit = lambda fn: fn
        triton.cdiv = lambda a, b: (a + b - 1) // b
        tl = types.ModuleType("triton.language")
        tl.constexpr = int
        triton.language = tl
        spec = importlib.util.spec_from_file_location("_paged_gqa_host", Path(__file__).with_name("paged_gqa.py"))
        mod = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"torch": fake_torch, "triton": triton, "triton.language": tl}):
            spec.loader.exec_module(mod)

        class Meta:
            def __init__(self, shape, dtype):
                self.shape, self.dtype, self.device = shape, dtype, "cuda:0"
                self.ndim, self.is_cuda = len(shape), True
            def __len__(self):
                return self.shape[0]
            def size(self, axis):
                return self.shape[axis]
            def is_contiguous(self):
                return True

        paged = mod.PagedGQA.__new__(mod.PagedGQA)
        paged.keys = Meta((1, 16, 2, 256), fake_torch.bfloat16)
        paged.block_size, paged.max_context = 16, 2041
        slots = Meta((2,), fake_torch.long)
        table = Meta((4, 128), fake_torch.int32)
        self.assertEqual(paged._metadata(2, "cuda:0", Meta((2,), fake_torch.long), slots, table, None), (2, 1, 2041))
        self.assertEqual(paged._metadata(6, "cuda:0", Meta((6,), fake_torch.long), slots, table,
                                         Meta((2,), fake_torch.long)), (2, 3, 2041))
        with self.assertRaisesRegex(ValueError, "prefill requires"):
            paged._metadata(6, "cuda:0", Meta((6,), fake_torch.long), slots, table, None)
        with self.assertRaisesRegex(ValueError, "supported dense context"):
            paged._metadata(2, "cuda:0", Meta((2,), fake_torch.long), slots, Meta((4, 129), fake_torch.int32), None)
        with self.assertRaisesRegex(ValueError, "positions"):
            paged._metadata(2, "cuda:0", Meta((2,), fake_torch.int32), slots, table, None)
        for n in (0, 3):
            with self.assertRaisesRegex(ValueError, "rectangular"):
                paged._metadata(n, "cuda:0", Meta((n,), fake_torch.long), slots, table, None)
        wrong_device = Meta((2,), fake_torch.long)
        wrong_device.device = "cuda:1"
        noncontiguous = Meta((2,), fake_torch.long)
        noncontiguous.is_contiguous = lambda: False
        for bad in (wrong_device, noncontiguous):
            with self.assertRaisesRegex(ValueError, "positions"):
                paged._metadata(2, "cuda:0", bad, slots, table, None)


class HostLaunchTests(unittest.TestCase):
    """Bind every launch against the actual Triton function signature on the host."""

    def test_decode_prefill_and_gate_launch_contracts(self):
        import inspect
        import sys
        import types
        from pathlib import Path
        from unittest.mock import patch

        launches = []
        class Kernel:
            def __init__(self, fn):
                self.fn = fn
            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    bound = inspect.signature(self.fn).bind(*args)
                    launches.append((self.fn.__name__, grid, bound.arguments, kwargs))
                return launch

        fake_torch = types.ModuleType("torch")
        for name in ("bfloat16", "float32", "long", "int32"):
            setattr(fake_torch, name, object())
        triton = types.ModuleType("triton")
        triton.jit = Kernel
        triton.cdiv = lambda a, b: (a + b - 1) // b
        tl = types.ModuleType("triton.language")
        tl.constexpr = int
        triton.language = tl
        spec = importlib.util.spec_from_file_location("_paged_gqa_launches", Path(__file__).with_name("paged_gqa.py"))
        mod = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"torch": fake_torch, "triton": triton, "triton.language": tl}):
            spec.loader.exec_module(mod)

        class Meta:
            def __init__(self, shape, dtype, device="cuda:0"):
                self.shape, self.dtype, self.device = shape, dtype, device
                self.ndim = len(shape)
            def __len__(self):
                return self.shape[0]
            def size(self, axis):
                return self.shape[axis]
            def stride(self, axis):
                axis %= self.ndim
                return math.prod(self.shape[axis + 1:])
            def is_contiguous(self):
                return True
            def new_empty(self, shape):
                return Meta(shape, self.dtype, self.device)

        fake_torch.empty = lambda shape, *, device, dtype: Meta(shape, dtype, device)
        paged = mod.PagedGQA.__new__(mod.PagedGQA)
        paged.num_pages, paged.block_size, paged.max_context = 256, 16, 2048
        paged.num_query_heads, paged.num_kv_heads, paged.head_dim, paged.group = 16, 2, 256, 8
        paged.keys = Meta((256, 16, 2, 256), fake_torch.bfloat16)
        paged.values = Meta((256, 16, 2, 256), fake_torch.bfloat16)
        slots, tables = Meta((2,), fake_torch.long), Meta((2, 128), fake_torch.int32)
        def rows(n):
            return (Meta((n, 16, 256), fake_torch.bfloat16), Meta((n, 2, 256), fake_torch.bfloat16),
                    Meta((n, 2, 256), fake_torch.bfloat16), Meta((n,), fake_torch.long))

        q, k, v, positions = rows(2)
        result = paged(q, k, v, positions, slots, tables, gate=q)
        self.assertEqual(result.shape, (2, 16, 256))
        self.assertEqual([x[0] for x in launches], ["_write_pages", "_decode_parts", "_decode_finish"])
        self.assertEqual(launches[0][2]["CONTEXT"], 2048)
        self.assertEqual(launches[-1][2]["HAS_GATE"], True)
        launches.clear()
        q, k, v, positions = rows(6)
        result = paged(q, k, v, positions, slots, tables, Meta((2,), fake_torch.long))
        self.assertEqual(result.shape, (6, 16, 256))
        self.assertEqual([x[0] for x in launches], ["_write_pages", "_prefill"])
        self.assertEqual(launches[-1][2]["T"], 3)
        self.assertEqual(launches[-1][2]["HAS_GATE"], False)
        launches.clear()
        q, k, v, positions = rows(2)
        paged(q, k, v, positions, slots, tables, Meta((2,), fake_torch.long))
        self.assertEqual([x[0] for x in launches], ["_write_pages", "_prefill"])


@unittest.skipUnless(HAS_CUDA, "requires CUDA, PyTorch and Triton")
class PagedGQATests(unittest.TestCase):
    def setUp(self):
        from paged_gqa import PagedGQA
        self.PagedGQA = PagedGQA
        torch.manual_seed(3214)

    def layout(self, count, h, kv, d, context=2048):
        pages_per_slot = math.ceil(context / 16)
        pages = count * pages_per_slot
        paged = self.PagedGQA(pages, 16, h, kv, d, context, device="cuda")
        table = torch.randperm(pages, device="cuda").to(torch.int32).reshape(count, pages_per_slot).contiguous()
        return paged, table

    def test_fragmented_decode_b16_and_context_2048(self):
        paged, tables = self.layout(16, 16, 2, 256)
        paged.keys.copy_(torch.randn_like(paged.keys) * .4)
        paged.values.copy_(torch.randn_like(paged.values) * .4)
        slots = torch.tensor([15, 3, 10, 0, 9, 2, 14, 7, 4, 12, 1, 13, 5, 11, 6, 8], device="cuda")
        pos = torch.tensor([0, 1, 15, 16, 17, 31, 32, 63, 87, 127, 191, 255, 511, 1023, 1535, 2047], device="cuda")
        q = torch.randn(16, 16, 256, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(16, 2, 256, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        gate = torch.randn_like(q)
        actual = paged(q, k, v, pos, slots, tables, gate=gate)
        assert_near(self, actual, dense_oracle(paged, q, pos, slots, tables, gate=gate))
        physical = tables[slots, pos // 16].long()
        self.assertTrue(torch.equal(paged.keys[physical, pos % 16], k))
        self.assertTrue(torch.equal(paged.values[physical, pos % 16], v))

    def test_padded_prefill_and_other_head_shape(self):
        for h, kv, d in ((16, 2, 256), (8, 2, 128)):
            with self.subTest(heads=(h, kv, d)):
                paged, tables = self.layout(3, h, kv, d, context=64)
                steps = 19
                slots = torch.tensor([2, 0, 1], device="cuda")
                lengths = torch.tensor([19, 7, 13], device="cuda")
                pos = torch.arange(steps, device="cuda").repeat(3)
                q = torch.randn(3 * steps, h, d, device="cuda", dtype=torch.bfloat16)
                k = torch.randn(3 * steps, kv, d, device="cuda", dtype=torch.bfloat16)
                v = torch.randn_like(k)
                for i, length in enumerate((19, 7, 13)):
                    pos[i * steps + length:(i + 1) * steps] = 0
                    q[i * steps + length:(i + 1) * steps] = float("nan")
                    k[i * steps + length:(i + 1) * steps] = float("nan")
                    v[i * steps + length:(i + 1) * steps] = float("nan")
                out = paged(q, k, v, pos, slots, tables, lengths)
                ref = dense_oracle(paged, q, pos, slots, tables, lengths)
                mask = (torch.arange(steps, device="cuda")[None, :] < lengths[:, None]).flatten()
                assert_near(self, out, ref, mask)
                rows = torch.arange(3 * steps, device="cuda")[mask]
                physical = tables[slots[rows // steps], pos[rows] // 16].long()
                self.assertTrue(torch.equal(paged.keys[physical, pos[rows] % 16], k[rows]))
                self.assertTrue(torch.equal(paged.values[physical, pos[rows] % 16], v[rows]))

    def test_graph_replay_page_clear_and_invalid_context(self):
        paged, tables = self.layout(4, 8, 2, 128, context=33)
        paged.keys.copy_(torch.randn_like(paged.keys))
        paged.values.copy_(torch.randn_like(paged.values))
        pages = tables[torch.tensor([0, 3], device="cuda"), torch.tensor([2, 1], device="cuda")].long()
        keep = tables[1, 0].long()
        before = paged.keys[keep].clone(), paged.values[keep].clone()
        paged.clear(pages)
        self.assertEqual(torch.count_nonzero(paged.keys[pages]).item(), 0)
        self.assertEqual(torch.count_nonzero(paged.values[pages]).item(), 0)
        self.assertTrue(torch.equal(paged.keys[keep], before[0]))
        self.assertTrue(torch.equal(paged.values[keep], before[1]))
        q = torch.randn(4, 8, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(4, 2, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        pos = torch.tensor([1, 16, 20, 32], device="cuda")
        slots = torch.tensor([0, 1, 2, 3], device="cuda")
        paged(q, k, v, pos, slots, tables)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = paged(q, k, v, pos, slots, tables)
        pos.copy_(torch.tensor([32, 10, 25, 16], device="cuda"))
        slots.copy_(torch.tensor([3, 1, 0, 2], device="cuda"))
        graph.replay()
        assert_near(self, out, dense_oracle(paged, q, pos, slots, tables))
        sentinel_page = tables[slots[0], 0].long()
        sentinel = paged.keys[sentinel_page].clone()
        for position in (-1, 33, 2**32):
            bad = paged(q[:1], k[:1], v[:1], torch.tensor([position], device="cuda"), slots[:1], tables)
            self.assertTrue(torch.isnan(bad).all().item())
        self.assertTrue(torch.equal(paged.keys[sentinel_page], sentinel))
        bad = paged(q[:1], k[:1], v[:1], pos[:1], torch.tensor([2**32], device="cuda"), tables)
        self.assertTrue(torch.isnan(bad).all().item())
        bad = paged(q[:1], k[:1], v[:1], pos[:1], slots[:1], tables,
                    torch.tensor([2**32], device="cuda"))
        self.assertTrue(torch.isnan(bad).all().item())


if __name__ == "__main__":
    unittest.main()
