"""CPU coverage for Qwen4 prefix snapshots and restart semantics."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from prefill import PrefixCache, _Point, prefill
from qwen_snapshot import restore_tensors, snapshot_tensors


class Target:
    """Small deterministic model with Qwen4-shaped append-only/recurrent state."""

    def __init__(self, *, fp8=False):
        c = self.c = SimpleNamespace(context=32, vocab_size=53, hidden_size=4, hc_count=2,
                                     num_hidden_layers=3, num_key_value_heads=2, head_dim=3,
                                     indexer_compress_ratio=4, indexer_head_dim=5,
                                     layer_types=["linear_attention", "indexed_attention", "full_attention"])
        self.positions = SimpleNamespace(ids=torch.arange(c.context + 4))
        self.embed = torch.zeros(c.vocab_size, c.hidden_size, dtype=torch.bfloat16)
        state = torch.zeros(1, 2, 2, dtype=torch.float32)
        history = torch.zeros(3, 4, dtype=torch.bfloat16)
        ple = SimpleNamespace(prev=torch.zeros(2, dtype=torch.long),
                              conv=SimpleNamespace(history=torch.zeros(2, 4, dtype=torch.bfloat16)))
        recurrent = SimpleNamespace(state=state, conv=SimpleNamespace(history=history))
        self.layers = [SimpleNamespace(attn=recurrent, ple=ple)]
        for columns in (True, False):
            kv = torch.zeros(c.context, 2, 3, dtype=torch.bfloat16)
            if fp8:
                kv = kv.to(torch.float8_e4m3fn)
            attn = SimpleNamespace(r=4, keys=kv.clone(), values=kv.clone(),
                                   raw=torch.zeros(36, 5, dtype=torch.bfloat16),
                                   pool=torch.zeros(9, 5, dtype=torch.bfloat16 if columns else torch.float32),
                                   columns=torch.zeros(5, 16, dtype=torch.bfloat16) if columns else None)
            self.layers.append(SimpleNamespace(attn=attn, ple=None))

    def prefix_states(self):
        layer = self.layers[0]
        yield layer.attn.state
        yield layer.attn.conv.history
        yield layer.ple.prev
        yield layer.ple.conv.history

    def reset(self):
        for state in self.prefix_states():
            state.zero_()

    def __call__(self, ids, pos, limit, indexed, layers=None, verify=False, **kwargs):
        features = []
        state, history, prev, ple_history = tuple(self.prefix_states())
        for token, p in zip(ids.tolist(), pos.tolist()):
            # Depend on all state families, including an incomplete raw group.
            score = int(state.flatten()[0]) + int(prev[0]) + token
            for layer in self.layers[1:]:
                a = layer.attn
                score += int(a.keys[:p].float().sum())
                score += int(a.values[:p].float().sum())
                if indexed:
                    score += int(a.pool[:p // a.r].float().sum())
                    score += int(a.raw[p // a.r * a.r:p].float().sum())
            score %= 17
            state.fill_(score)
            history.copy_(torch.cat((history[1:], history.new_full((1, 4), score))))
            prev.copy_(torch.tensor([token, int(prev[0])], dtype=prev.dtype))
            ple_history.copy_(torch.cat((ple_history[1:], ple_history.new_full((1, 4), score))))
            for layer in self.layers[1:]:
                a = layer.attn
                a.keys[p].copy_(torch.full_like(a.keys[p], score % 4))
                a.values[p].copy_(torch.full_like(a.values[p], (score + 1) % 4))
                if indexed:
                    a.raw[p].fill_(score % 4)
                if indexed and (p + 1) % a.r == 0:
                    group = p // a.r
                    a.pool[group].copy_(a.raw[p + 1 - a.r:p + 1].float().mean(0))
                    if a.columns is not None:
                        a.columns[:, group].copy_(a.pool[group])
            if layers:
                features.append(torch.full((len(layers) * self.c.hidden_size,), score, dtype=torch.bfloat16))
            elif layers is not None:
                features.append(torch.full((self.c.hc_count, self.c.hidden_size), score, dtype=torch.bfloat16))
        if layers is None:
            return torch.arange(self.c.vocab_size, dtype=torch.float32) + score
        return torch.tensor([score], dtype=torch.long), torch.stack(features)


def buffers(model):
    tensors = list(model.prefix_states())
    for layer in model.layers[1:]:
        a = layer.attn
        tensors.extend([a.keys, a.values, a.raw, a.pool])
        if a.columns is not None:
            tensors.append(a.columns)
    return tensors


def same(a, b):
    # CPU PyTorch has limited comparison support for float8.
    if a.dtype == torch.float8_e4m3fn:
        a, b = a.float(), b.float()
    torch.testing.assert_close(a, b, rtol=0, atol=0)


class SnapshotTest(unittest.TestCase):
    def save_and_open(self, tensors):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "point.safetensors"
            save_file({key: value.contiguous() for key, value in tensors.items()}, path)
            with safe_open(path, framework="pt", device="cpu") as saved:
                return {key: saved.get_tensor(key) for key in saved.keys()}

    def test_partial_group_round_trip_and_pointer_identity(self):
        model = Target()
        prompt = list(range(1, 8))
        result, hidden = prefill(model, prompt, 4, True,
                                 SimpleNamespace(layers=(1,), indexed=True, window=5))
        point = _Point(len(prompt), tuple(s.clone() for s in model.prefix_states()), hidden, result)
        # The checkpoint's recurrent state must not be read from the live model.
        for state in model.prefix_states():
            state.fill_(99)
        packed = self.save_and_open(snapshot_tensors(model, point, indexed=True))
        target = Target()
        for tensor in buffers(target):
            tensor.fill_(9)
        before_states = [s.clone() for s in target.prefix_states()]
        pointers = [x.data_ptr() for x in buffers(target)]
        restored = restore_tensors(target, len(prompt), packed, indexed=True, draft=(1,), window=4)
        self.assertEqual(pointers, [x.data_ptr() for x in buffers(target)])
        for actual, before in zip(target.prefix_states(), before_states, strict=True):
            same(actual, before)
        for actual, wanted in zip(restored.states, point.states, strict=True):
            same(actual, wanted)
        same(restored.hidden, hidden)
        same(restored.result, result)
        for index, layer in enumerate(target.layers[1:]):
            a = layer.attn
            original = model.layers[index + 1].attn
            same(a.keys[:7], original.keys[:7])
            same(a.values[:7], original.values[:7])
            same(a.raw[4:7], original.raw[4:7])
            same(a.pool[:1], original.pool[:1])
            if a.columns is not None:
                same(a.columns[:, :1], original.pool[:1].T)
            self.assertTrue(torch.all(a.raw[:4] == 9))
            self.assertTrue(torch.all(a.keys[7:] == 9))
        # Point tensors own their storage after mapped source buffers change.
        for tensor in packed.values():
            if tensor.numel():
                tensor.zero_()
        for actual, wanted in zip(restored.states, point.states, strict=True):
            same(actual, wanted)
        same(restored.hidden, hidden)
        same(restored.result, result)

    def test_exact_and_aligned_partial_hits_match_cold_prefill(self):
        prompt = list(range(1, 12))
        draft = SimpleNamespace(layers=(1,), indexed=True, window=6)
        source, cache = Target(), PrefixCache()
        result, hidden = prefill(source, prompt, 4, True, draft, cache, "tenant")
        points = {p.end: self.save_and_open(snapshot_tensors(source, p, indexed=True)) for p in cache.points}
        self.assertEqual(set(points), {8, 11})
        for end, incoming in ((11, prompt), (8, prompt[:8] + [4, 8, 2])):
            with self.subTest(end=end):
                restored_model = Target()
                point = restore_tensors(restored_model, end, points[end], indexed=True, draft=(1,), window=5)
                restored_cache = PrefixCache()
                restored_cache.key = ("tenant", True, (1,), 5, 4)
                restored_cache.tokens = tuple(prompt)
                restored_cache.points = [point]
                actual = prefill(restored_model, incoming, 4, True, draft, restored_cache, "tenant")
                expected = prefill(Target(), incoming, 4, True, draft)
                self.assertEqual(restored_cache.hit, end)
                same(actual[0], expected[0])
                same(actual[1], expected[1])
                if end == len(prompt):
                    same(actual[0], result)
                    same(actual[1], hidden)

    def test_chunk_boundary_inside_a_qsa_group_matches_cold_prefill(self):
        prompt = list(range(1, 9))
        draft = SimpleNamespace(layers=(1,), indexed=True, window=6)
        source, cache = Target(), PrefixCache()
        prefill(source, prompt, 3, True, draft, cache, "tenant")
        point = next(point for point in cache.points if point.end == 6)
        packed = self.save_and_open(snapshot_tensors(source, point, indexed=True))
        target = Target()
        loaded = restore_tensors(target, 6, packed, indexed=True, draft=(1,), window=5)
        restored_cache = PrefixCache()
        restored_cache.key = ("tenant", True, (1,), 5, 3)
        restored_cache.tokens = tuple(prompt)
        restored_cache.points = [loaded]
        incoming = prompt[:6] + [10, 11, 12]
        actual = prefill(target, incoming, 3, True, draft, restored_cache, "tenant")
        expected = prefill(Target(), incoming, 3, True, draft)
        self.assertEqual(restored_cache.hit, 6)
        same(actual[0], expected[0])
        same(actual[1], expected[1])

    def test_partial_group_closure_matches_real_qsa_cpu_path(self):
        from attention import Attention

        def prepare():
            target = Target()
            old = target.layers[1].attn
            attn = Attention.__new__(Attention)
            attn.__dict__.update(old.__dict__)
            attn.j, attn.d = 5, 3
            attn.api = SimpleNamespace(thor=False)
            attn.c = SimpleNamespace(rms_norm_eps=1e-6)
            attn.gains = [None, None, None, torch.ones(attn.j)]
            def angles(positions):
                phase = positions.float()[:, None, None] / 7
                return phase.cos().bfloat16(), phase.sin().bfloat16()
            attn.positions = SimpleNamespace(ids=target.positions.ids, angles=angles)
            target.layers[1].attn = attn
            return target

        source = prepare()
        ik = torch.arange(60, dtype=torch.float32).reshape(12, 5).bfloat16() / 8
        source.layers[1].attn._append_groups(ik[:6], torch.arange(6))
        point = _Point(6, tuple(s.clone() for s in source.prefix_states()), None,
                       torch.zeros(source.c.vocab_size, dtype=torch.float32))
        packed = self.save_and_open(snapshot_tensors(source, point, indexed=True))
        target = prepare()
        restore_tensors(target, 6, packed, indexed=True, draft=None, window=None)
        for model in (source, target):
            model.layers[1].attn._append_groups(ik[6:], torch.arange(6, 12))
        a, b = source.layers[1].attn, target.layers[1].attn
        same(a.pool[:3], b.pool[:3])
        same(a.columns[:, :3], b.columns[:, :3])
        same(a.raw[4:12], b.raw[4:12])

    def test_nondraft_and_stream_draft_shapes_and_fp8_kv(self):
        for draft, window in ((None, None), ((), None)):
            with self.subTest(draft=draft):
                model = Target(fp8=True)
                spec = None if draft is None else SimpleNamespace(layers=draft, indexed=False)
                result, hidden = prefill(model, [2, 3, 5, 7], 4, True, spec)
                point = _Point(4, tuple(s.clone() for s in model.prefix_states()), hidden, result)
                packed = self.save_and_open(snapshot_tensors(model, point, indexed=True))
                target = Target(fp8=True)
                actual = restore_tensors(target, 4, packed, indexed=True, draft=draft, window=window)
                same(actual.result, result)
                if hidden is None:
                    self.assertIsNone(actual.hidden)
                else:
                    same(actual.hidden, hidden)
                for src, dst in zip(model.layers[1:], target.layers[1:], strict=True):
                    same(src.attn.keys[:4], dst.attn.keys[:4])
                    same(src.attn.values[:4], dst.attn.values[:4])

    def test_multiple_draft_feature_layers_with_and_without_sliding_window(self):
        for indexed, window in ((True, 4), (False, None)):
            with self.subTest(indexed=indexed):
                draft = SimpleNamespace(layers=(0, 2), indexed=window is not None, window=5)
                model = Target()
                result, hidden = prefill(model, [2, 4, 6, 8, 10, 12, 14], 3, indexed, draft)
                point = _Point(7, tuple(s.clone() for s in model.prefix_states()), hidden, result)
                packed = self.save_and_open(snapshot_tensors(model, point, indexed=indexed))
                loaded = restore_tensors(Target(), 7, packed, indexed=indexed,
                                         draft=draft.layers, window=window)
                self.assertEqual(loaded.hidden.shape, (window or 7, 8))
                same(loaded.hidden, hidden)
                same(loaded.result, result)

    def test_dense_snapshots_never_persist_stale_qsa_index_data(self):
        model = Target()
        for layer in model.layers[1:]:
            layer.attn.raw.fill_(71)
            layer.attn.pool.fill_(72)
            if layer.attn.columns is not None:
                layer.attn.columns.fill_(73)
        prompt = [1, 2, 3, 4, 5, 6, 7]
        result, hidden = prefill(model, prompt, 3, False)
        point = _Point(len(prompt), tuple(s.clone() for s in model.prefix_states()), hidden, result)
        packed = self.save_and_open(snapshot_tensors(model, point, indexed=False))
        self.assertFalse(any(name.endswith((".raw", ".pool")) for name in packed))
        target = Target()
        for layer in target.layers[1:]:
            layer.attn.raw.fill_(81)
            layer.attn.pool.fill_(82)
            if layer.attn.columns is not None:
                layer.attn.columns.fill_(83)
        loaded = restore_tensors(target, len(prompt), packed, indexed=False, draft=None, window=None)
        for layer in target.layers[1:]:
            self.assertTrue(torch.all(layer.attn.raw == 81))
            self.assertTrue(torch.all(layer.attn.pool == 82))
            if layer.attn.columns is not None:
                self.assertTrue(torch.all(layer.attn.columns == 83))
        same(loaded.result, result)
        for src, dst in zip(model.layers[1:], target.layers[1:], strict=True):
            same(src.attn.keys[:len(prompt)], dst.attn.keys[:len(prompt)])
            same(src.attn.values[:len(prompt)], dst.attn.values[:len(prompt)])
        with self.assertRaises(ValueError):
            restore_tensors(Target(), len(prompt), packed, indexed=True, draft=None, window=None)

    def test_invalid_input_rejected_before_any_live_buffer_changes(self):
        source = Target()
        draft = SimpleNamespace(layers=(1,), indexed=True, window=6)
        result, hidden = prefill(source, [1, 2, 3, 4, 5, 6, 7], 4, True, draft)
        point = _Point(7, tuple(s.clone() for s in source.prefix_states()), hidden, result)
        saved = self.save_and_open(snapshot_tensors(source, point, indexed=True))
        for key in saved:
            with self.subTest(key=key, error="shape"):
                target = Target()
                before = [t.clone() for t in buffers(target)]
                damaged = dict(saved)
                damaged[key] = torch.empty((saved[key].numel() + 1,), dtype=saved[key].dtype)
                with self.assertRaises((ValueError, TypeError)):
                    restore_tensors(target, 7, damaged, indexed=True, draft=(1,), window=5)
                for actual, old in zip(buffers(target), before, strict=True):
                    same(actual, old)
            with self.subTest(key=key, error="dtype"):
                target = Target()
                before = [t.clone() for t in buffers(target)]
                damaged = dict(saved)
                dtype = torch.int16 if saved[key].dtype != torch.int16 else torch.float32
                damaged[key] = torch.zeros(saved[key].shape, dtype=dtype)
                with self.assertRaises((ValueError, TypeError)):
                    restore_tensors(target, 7, damaged, indexed=True, draft=(1,), window=5)
                for actual, old in zip(buffers(target), before, strict=True):
                    same(actual, old)
        for end, changed, layers, window in ((0, saved, (1,), 5), (33, saved, (1,), 5),
                                             (7, {**saved, "unexpected": torch.zeros(1)}, (1,), 5),
                                             (7, saved, (1, 2), 5), (7, saved, (1,), 4),
                                             (7, saved, None, None),
                                             (7, saved, (1,), 0), (7, saved, (1, 1), 5),
                                             (7, saved, (3,), 5), (7, saved, None, 5)):
            with self.subTest(end=end, layers=layers, window=window):
                target = Target()
                before = [t.clone() for t in buffers(target)]
                with self.assertRaises((ValueError, TypeError)):
                    restore_tensors(target, end, changed, indexed=True, draft=layers, window=window)
                for actual, old in zip(buffers(target), before, strict=True):
                    same(actual, old)


if __name__ == "__main__":
    unittest.main()
