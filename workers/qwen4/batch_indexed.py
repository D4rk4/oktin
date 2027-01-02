"""Private QSA histories and layer-wise batching beyond Qwen4's dense window."""

from collections import OrderedDict, defaultdict
from copy import copy

import torch

from attention import Delta
from speculative import indexed_limit
from weights import project

PANEL_ROWS = 4096


def private_model(model, capacity, *, reuse_kv=False):
    """Share projections, experts, embeddings and positions. Only history is writable."""
    worker = copy(model)
    worker.layers = []
    for layer in model.layers:
        local = copy(layer)
        worker.layers.append(local)
        if layer.ple:
            local.ple = copy(layer.ple)
            local.ple.prev = layer.ple.prev.clone()
            local.ple.conv = copy(layer.ple.conv)
            local.ple.conv.history = torch.zeros_like(layer.ple.conv.history)
        a = local.attn = copy(layer.attn)
        if isinstance(a, Delta):
            a.conv = copy(a.conv)
            a.conv.history = torch.zeros_like(a.conv.history)
            a.state = torch.zeros_like(a.state)
        elif not reuse_kv:
            blocks = (capacity + a.r - 1) // a.r
            a.keys = torch.zeros_like(a.keys[:capacity])
            a.values = torch.zeros_like(a.values[:capacity])
            a.raw = torch.zeros_like(a.raw[: (blocks + 1) * a.r])
            a.pool = torch.zeros_like(a.pool[: blocks + 1])
            if a.columns is not None:
                a.columns = a.columns.new_zeros(a.j, ((blocks + 128) // 128) * 128)
    return worker


def _delta_group(attns, rows):
    """Run one packed chunk recurrence, with the original projection and convolution shapes."""
    from gate_math import cute_chunk

    first = attns[0]
    prepare, chunk = first.fla
    parts, gates = [], []
    for a, x in zip(attns, rows, strict=True):
        raw, z, left, right = a._inputs(x)
        qkv = a.conv(raw).contiguous()
        parts.append(
            prepare(qkv, left.contiguous(), right.contiguous(), a.a_log, a.dt_bias, a.hk, a.dk, a.dv)
        )
        gates.append(z)
    state = torch.stack([a.state for a in attns])
    args = [torch.cat(items)[None] if chunk is cute_chunk else torch.stack(items) for items in zip(*parts)]
    out, end = chunk(*args, initial_state=state, output_final_state=True)
    outputs = []
    for a, y, z, saved in zip(
        attns, out.reshape(len(rows), len(rows[0]), first.hv, first.dv), gates, end, strict=True
    ):
        a.state.copy_(saved)
        outputs.append(a._output(y, z))
    return outputs


def _panel(workers, ids, positions, limits, *, cache_only=False):
    """A synchronized group of equal-width panels. QSA ranks only the owning slot's keys."""
    model = workers[0]
    count, width = ids.shape
    if count == 1:
        return model(ids[0], positions[0], limits[0], True, kv_only=cache_only)
    angles = [model.positions.angles(p) for p in positions]
    hidden = model.embed.index_select(0, ids.flatten())[:, None].expand(-1, model.c.hc_count, -1)
    bulk = model.api.hc_step and 512 <= width <= 4096 and width % 16 == 0
    carry = [(x, None, None) for x in hidden.split(width)]
    for i, layer in enumerate(model.layers):
        layers = [w.layers[i] for w in workers]
        inputs, residual, scales = [], [], []
        for j, (x, block, scale) in enumerate(carry):
            if layers[j].ple:
                if block is not None:
                    x = layer.a.combine(x, block, scale)
                x = layers[j].ple(x, ids[j])
                block = scale = None
            if bulk:
                x, mixed, scale = layer.a.bulk(x, block, scale)
            else:
                mixed, scale = layer.a(x)
            residual.append(x)
            scales.append(scale)
            inputs.append(mixed)
        if cache_only and i == len(model.layers) - 1:
            for j, local in enumerate(layers):
                local.attn.append_only(inputs[j], positions[j], angles[j])
            return None
        # Keep saturated kernels at their native panel size. Packing beyond
        # 4096 changes MoE tactics and copies the full GDN activations.
        if isinstance(layer.attn, Delta) and layer.attn.fla and width >= 128 and width * count <= PANEL_ROWS:
            outputs = _delta_group([local.attn for local in layers], inputs)
        else:
            outputs = [
                local.attn(inputs[j], positions[j], angles[j], limits[j], True)
                for j, local in enumerate(layers)
            ]
        feed = []
        for j, y in enumerate(outputs):
            if bulk:
                x, mixed, scale = layer.b.bulk(residual[j], y, scales[j])
            else:
                x = layer.a.combine(residual[j], y, scales[j])
                mixed, scale = layer.b(x)
            residual[j], scales[j] = x, scale
            feed.append(mixed)
        if getattr(layer.mlp, "defer_shared", False) and not bulk:
            carry = [(layer.mlp(x, hc=(residual[j], scales[j])), None, None) for j, x in enumerate(feed)]
            continue
        if 128 <= width and width * count <= PANEL_ROWS:
            kwargs = {"prompt_lengths": (width,) * count} if getattr(layer.mlp, "split_router", False) else {}
            blocks = layer.mlp(torch.cat(feed), **kwargs).split(width)
        else:
            blocks = [layer.mlp(x) for x in feed]
        carry = [
            (x, b, s) if bulk else (layer.b.combine(x, b, s), None, None)
            for x, b, s in zip(residual, blocks, scales, strict=True)
        ]
    last = torch.cat([(layer.b.combine(x, b, s) if bulk else x)[-1:] for x, b, s in carry])
    mixed, _ = model.mixer(last)
    return project(model.api, mixed, model.head, fp32=model.api.indexed_fp32_head).float()


class IndexedBatch:
    """Allocate indexed state on demand, independent of the short-request page pool."""

    def __init__(self, dense, chunk):
        self.dense = dense
        model = self.model = dense.model
        if not 1 <= chunk <= 4096 or chunk % model.c.indexer_compress_ratio:
            raise ValueError("indexed prefill chunk must fit 4096 and align to the QSA block size")
        self.chunk = chunk
        self.capture = dense.capture
        self.active = {}
        self.idle = [(model.c.context, private_model(model, model.c.context, reuse_kv=True))]
        self.graphs = OrderedDict()

    def _reserve(self, end):
        size = indexed_limit(end, self.model.c.context)
        candidates = [(cap, i) for i, (cap, _) in enumerate(self.idle) if cap >= size]
        if candidates:
            return self.idle.pop(min(candidates)[1])
        # Discard undersized idle caches and any captures holding their addresses.
        if self.idle:
            self.graphs.clear()
            self.idle.clear()
        return size, private_model(self.model, size)

    def _bind(self, worker, slot):
        # The prefill views write straight into the shared decode banks.
        for i, layer in enumerate(worker.layers):
            if layer.ple:
                layer.ple.prev = self.dense.ple[i].prev[slot]
                layer.ple.conv.history = self.dense.ple[i].history[slot]
            if isinstance(layer.attn, Delta):
                layer.attn.state = self.dense.delta[i].state[slot]
                layer.attn.conv.history = self.dense.delta[i].history[slot]

    def prefill(self, prompts, slots, ends):
        groups = defaultdict(list)
        # Assign the largest requests first so a short request cannot occupy
        # the checkpoint's full-sized cache while a second copy is allocated.
        for j in sorted(range(len(slots)), key=ends.__getitem__, reverse=True):
            prompt, slot, end = prompts[j], slots[j], ends[j]
            cap, worker = self._reserve(end)
            self.active[slot] = (cap, worker, len(prompt), end)
            self._bind(worker, slot)
            worker.reset()
            for start in range(0, len(prompt), self.chunk):
                stop = min(start + self.chunk, len(prompt))
                groups[start, stop].append((j, worker, stop == len(prompt)))
        last = [None] * len(slots)
        for (start, stop), items in sorted(groups.items()):
            items.sort(key=lambda item: item[0])
            # Bound packed temporaries without changing the configured per-slot chunk.
            step = min(8, 16384 // (stop - start))
            for base in range(0, len(items), step):
                part = items[base : base + step]
                workers = [w for _, w, _ in part]
                pos = self.model.positions.ids[start:stop]
                ids = pos.new_tensor([prompts[j][start:stop] for j, _, _ in part])
                cache_only = self.model.cache_only and not any(final for _, _, final in part)
                scores = _panel(workers, ids, [pos] * len(part), [stop] * len(part), cache_only=cache_only)
                if scores is not None:
                    for (j, _, final), row in zip(part, scores.view(len(part), -1), strict=True):
                        if final:
                            last[j] = row
        return torch.stack(last)

    def _decode_rows(self, workers, limits, buf):
        ids, pos, active = buf.unbind()
        if len(workers) == 1:
            return workers[0](ids, pos, limits[0], True)[None]
        panels = []
        for start in range(0, len(workers), 8):
            idx = slice(start, start + 8)
            x = self.dense._layers(
                ids[idx], pos[idx], active[idx], None, None, None, indexed=(workers[idx], limits[idx])
            )
            mixed, _ = self.model.mixer(x)
            fp32 = self.model.api.indexed_fp32_head
            scores = project(self.model.api, mixed, self.model.head, fp32=fp32).float()
            if fp32:
                for j, worker in enumerate(workers[idx]):
                    if worker is None:
                        scores[j].copy_(scores[j].bfloat16())
            panels.append(scores)
        return torch.cat(panels) if len(panels) > 1 else panels[0]

    def decode(self, tokens, positions, slots):
        workers, limits = [], []
        dense_slots, dense_pos = [], []
        for slot, pos in zip(slots, positions, strict=True):
            if slot not in self.active:
                workers.append(None)
                limits.append(None)
                dense_slots.append(slot)
                dense_pos.append(pos)
                continue
            cap, worker, cached, end = self.active[slot]
            if pos != cached or pos >= end:
                raise ValueError("invalid indexed decode position")
            workers.append(worker)
            limits.append(indexed_limit(pos + 1, self.model.c.context) if self.capture else pos + 1)
        if dense_slots:
            self.dense.pool.check(dense_slots, dense_pos, new=False)
            self.dense._extend(dense_slots, [p + 1 for p in dense_pos])
        key = (tuple(workers), tuple(slots), tuple(limits))
        data = self.model.positions.ids.new_tensor([tokens, positions, slots])

        if not self.capture:
            out = self._decode_rows(workers, limits, data)
        elif key not in self.graphs:
            # Warm the exact kernel shapes with one real step. No stateful dry run.
            out = self._decode_rows(workers, limits, data)
            self.graphs[key] = None
            if len(self.graphs) > 8:
                self.graphs.popitem(last=False)
        else:
            self.graphs.move_to_end(key)
            if self.graphs[key] is None:
                graph = torch.cuda.CUDAGraph()
                inputs = data.clone()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    result = self._decode_rows(workers, limits, inputs)
                self.graphs[key] = graph, inputs, result
            graph, inputs, result = self.graphs[key]
            inputs.copy_(data)
            graph.replay()
            out = result.clone()
        for slot in slots:
            if slot not in self.active:
                continue
            cap, worker, cached, end = self.active[slot]
            self.active[slot] = (cap, worker, cached + 1, end)
        return out

    def release(self, slot):
        cap, worker, cached, _ = self.active.pop(slot)
        worker.reset()
        for layer in worker.layers:
            a = layer.attn
            if isinstance(a, Delta):
                continue
            a.keys[:cached].zero_()
            a.values[:cached].zero_()
            a.raw[:cached].zero_()
            a.pool[: cached // a.r + 1].zero_()
            # Partial groups write to the spare final block in graph mode.
            a.pool[-1].zero_()
            if a.columns is not None:
                a.columns[:, : cached // a.r + 1].zero_()
                a.columns[:, len(a.pool) - 1].zero_()
        self.idle.append((cap, worker))


class LongBatch:
    """Route at admission, before the first KV write. Keep slot identity through release."""

    def __init__(self, dense, chunk):
        self.dense = dense
        self.model, self.pool = dense.model, dense.pool
        self.context = self.model.c.context
        self.indexed = IndexedBatch(dense, chunk)

    def warmup(self):
        self.dense.warmup()

    def release(self, slot):
        if slot in self.indexed.active:
            self.indexed.release(slot)
        else:
            self.dense.release(slot)

    def prefill_requests(self, prompts, slots, limits):
        return self.prefill_logits(prompts, slots, limits).argmax(-1).tolist()

    def prefill(self, prompts, slots):
        return self.prefill_logits(prompts, slots).argmax(-1).tolist()

    def _check(self, slots, rows):
        if (
            not slots
            or len(slots) != len(rows)
            or len(set(slots)) != len(slots)
            or any(not 0 <= s < self.pool.capacity for s in slots)
        ):
            raise ValueError("invalid batch or duplicate slot")

    def prefill_logits(self, prompts, slots, limits=None):
        self._check(slots, prompts)
        if limits is None:
            limits = [self.context - len(p) if len(p) >= self.pool.context else 1 for p in prompts]
        ends = [len(p) + limit for p, limit in zip(prompts, limits, strict=True)]
        if any(not p or limit < 1 or end > self.context for p, limit, end in zip(prompts, limits, ends)):
            raise ValueError("invalid prompt or generation budget")
        if any(s in self.indexed.active or self.pool.cached[s] for s in slots):
            raise ValueError("slot already active")
        mask = [end > self.pool.context for end in ends]
        if not any(mask):
            return self.dense.prefill_logits(prompts, slots)
        if all(mask):
            return self.indexed.prefill(prompts, slots, ends)
        result = [None] * len(slots)
        for indexed in (False, True):
            indices = [i for i, flag in enumerate(mask) if flag == indexed]
            active = [slots[i] for i in indices]
            rows = [prompts[i] for i in indices]
            if indexed:
                scores = self.indexed.prefill(rows, active, [ends[i] for i in indices])
            else:
                scores = self.dense.prefill_logits(rows, active)
            for i, row in zip(indices, scores, strict=True):
                result[i] = row
        return torch.stack(result)

    def decode(self, tokens, positions, slots, *, logits=False):
        self._check(slots, tokens)
        if len(positions) != len(slots):
            raise ValueError("one position required per slot")
        if not any(s in self.indexed.active for s in slots):
            return self.dense.decode(tokens, positions, slots, logits=logits)
        # One graph owns the entire live batch, including dense rows.
        scores = self.indexed.decode(tokens, positions, slots)
        return scores if logits else scores.argmax(-1).tolist()
