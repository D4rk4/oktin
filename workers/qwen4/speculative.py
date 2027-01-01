"""Optional greedy drafts, verified and committed by the target model."""
import os
from pathlib import Path

import torch

from numerics import enabled
from prefill import prefill


def load_draft(mode, root, model, api):
    if mode == "off":
        return None
    if mode == "ngram":
        from ngram import Ngram
        return Ngram(api)
    if mode == "mtp":
        from mtp import Mtp
        return Mtp(root, model, api)
    if mode == "dflash2":
        from dflash import DFlash
        path = os.environ.get("OKTIN_DFLASH2_DIR")
        if not path:
            raise ValueError("dflash2 requires OKTIN_DFLASH2_DIR")
        return DFlash(Path(path), model)
    raise ValueError("this worker supports off, ngram, mtp and dflash2")


def dense_limit(end, capacity):
    # The SDPA reduction can change with the KV span. Pick the same bucket
    # regardless of how many proposed tokens survived the confidence cutoff.
    return min(capacity, max(512, 1 << (end - 1).bit_length()))


def indexed_limit(end, capacity):
    limit = max(256, 1 << (end - 1).bit_length())
    if limit > 131072:
        # Split each subsequent doubling into four intervals. At 128K+1
        # only 40,960 index rows need scoring instead of 65,536. Both the
        # verifier and one-token decode use the same upper bound.
        step = limit // 8
        # Add just one graph family per doubling, for requests that barely
        # exceed the previous power of two. At 128K + 1 the verifier scores
        # 33792 groups. Sharing this bucket with decode preserves the anchor.
        first = limit // 2 + limit // 64
        if end <= first and enabled("OKTIN_Q4_SHORT_BUCKET"):
            limit = first
        else:
            limit = ((end + step - 1) // step) * step
    return min(capacity, limit)


class _Replay:
    """Two per-layer buffers. One control pair is shared by all graph widths."""
    def __init__(self, model):
        c = model.c
        width = (c.linear_num_value_heads * (1 + c.linear_value_head_dim)
                 + c.linear_num_key_heads * c.linear_key_head_dim)
        self.control = model.positions.ids.new_zeros(2, dtype=torch.int32)
        self.records = {s.data_ptr(): s.new_empty((2, 7, width)) for s in model.delta_states()}

    def accept(self, n):
        # The anchor is already in state. Only the next verifier reads the suffix.
        self.control[0].bitwise_xor_(1)
        if isinstance(n, torch.Tensor):
            self.control[1].copy_(n)
        else:
            self.control[1].fill_(n)


class _Rewind(list):
    """History callbacks for convolution and lexical state, plus optional GDN replay."""
    def __init__(self, replay):
        super().__init__()
        self.replay = replay


class _DeviceCommit(_Rewind):
    """Commit each convolution and lexical history once, inside the verifier graph."""
    def __init__(self, replay):
        super().__init__(replay)
        self.pending = []

    def defer_history(self, history, padded):
        if len(history):
            self.pending.append((history, padded))

    def commit(self, ids, predicted):
        # Position zero is the anchor. A mismatch at input i keeps the target
        # prediction at i - 1 but excludes the rejected input from every state.
        n = len(ids)
        width = max((len(h) for h, _ in self.pending), default=0)
        offsets = torch.arange(max(width, n), device=ids.device)
        accepted = offsets[0] + 1 if n == 1 else torch.where(
            predicted[:-1] != ids[1:], offsets[1:n], n).amin()
        self.replay.accept(accepted)
        indices = offsets[:width] + accepted
        for history, padded in self.pending:
            index = indices[:len(history)]
            if padded.dtype == history.dtype:
                torch.index_select(padded, 0, index, out=history)
            else:
                # Lexical state can use a narrower integer type than token IDs.
                history.copy_(padded.index_select(0, index))
        self.packet = torch.cat((accepted.view(1), predicted))


class Greedy:
    """Verify one anchor and its proposed successors in a causal target pass."""
    def __init__(self, model, draft, graph):
        self.target, self.draft = model, draft
        self.propose = getattr(draft, "propose_graph", draft.propose) if graph else draft.propose
        self.limit = min(model.c.indexer_budget, model.c.context)
        self.indexed = False
        self.draft_tokens = self.accepted_tokens = 0
        self.ids = model.positions.ids.new_empty(draft.width + 1)
        self.pos = torch.empty_like(self.ids)
        self.graphs = {} if graph else None
        api = getattr(model, "api", None)
        compact = (getattr(api, "thor", False) and draft.width <= 7
                   and hasattr(api, "oktin_q4_gdn_replay"))
        self.replay = _Replay(model) if compact else None
        self.device_commit = compact and graph and enabled("OKTIN_Q4_GRAPH_COMMIT")
        self.states = [] if compact else [(t, torch.empty_like(t)) for t in model.delta_states()]

    def _record(self, args):
        if self.device_commit:
            rewind = _DeviceCommit(self.replay)
            result = self.target(*args, rewind=rewind)
            rewind.commit(args[0], result[0])
            return result, rewind
        # Returned callbacks own this graph's history and GDN tensors across replays.
        # A single-token tail may need to consume the previous block's updates.
        rewind = _Rewind(self.replay) if self.replay is not None or len(args[0]) > 1 else None
        if rewind is not None:
            for state, saved in self.states:
                saved.copy_(state)
        return self.target(*args, rewind=rewind), rewind

    def _bucket(self, end):
        if self.indexed:
            return indexed_limit(end, self.target.c.context)
        return dense_limit(end, self.limit)

    def _step(self, ids, start):
        n = len(ids)
        self.ids[:n].copy_(ids)
        self.pos[:n].copy_(self.target.positions.ids[start:start+n])
        limit = self._bucket(start + n)
        args = self.ids[:n], self.pos[:n], limit, self.indexed, self.draft.layers, True
        if self.graphs is None:
            return self._record(args)
        key = (n, limit, self.indexed)
        if key not in self.graphs:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                result = self._record(args)
            self.graphs[key] = graph, result
        graph, result = self.graphs[key]
        graph.replay()
        return result

    def _verify(self, block, start):
        # A wider KV bucket may use a different reduction. End this block
        # at the same bucket as its first token, then propose again.
        room = self._bucket(start + 1) - start
        block = block[:room]
        (predicted, hidden), rewind = self._step(block, start)
        if self.device_commit:
            accepted, *chosen = rewind.packet.tolist()
        else:
            accepted = 1  # The first input is always the previous target decision.
            chosen, proposed = torch.stack((predicted, block)).tolist()
            while accepted < len(block) and chosen[accepted - 1] == proposed[accepted]:
                accepted += 1
            if self.replay is not None:
                self.replay.accept(accepted)
        self.draft_tokens += len(block) - 1
        self.accepted_tokens += accepted - 1
        if accepted < len(block):
            # Causal KV and complete index groups through the prefix are valid.
            # Later slots are masked until overwritten by the next block.
            for state, saved in self.states:
                state.copy_(saved)
            for restore in rewind:
                restore(accepted)
        return predicted[:accepted], hidden[:accepted], chosen[:accepted]

    def generate(self, prompt, limit, chunk, *, indexed=False, cache=None, tenant=None):
        self.indexed = indexed
        self.draft_tokens = self.accepted_tokens = 0
        if self.replay is not None:
            self.replay.control.zero_()
        if hasattr(self.draft, "reset"):
            self.draft.reset()
        first, hidden = prefill(self.target, prompt, chunk, indexed, self.draft, cache, tenant)
        yield int(first[0])
        if limit == 1:
            return
        start = len(prompt) - len(hidden)
        ids = self.ids.new_tensor(prompt[start + 1:])
        shifted = torch.cat((ids, first))
        recent = getattr(self.draft, "recent", None)
        if recent is not None:
            recent.observe(prompt[-recent.slots:])
        remain = limit - 1
        while remain:
            block = shifted[-1:]
            if remain > 1:
                proposal = self.propose(hidden, shifted, start)
                block = torch.cat((block, proposal))[:remain]
            start += len(shifted)
            shifted, hidden, committed = self._verify(block, start)
            remain -= len(committed)
            yield from committed
            if recent is not None and remain > 1:
                recent.observe(committed)
