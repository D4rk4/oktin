"""Optional greedy drafts, verified and committed by the target model."""
import os
from pathlib import Path

import torch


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


class Greedy:
    """Verify one anchor and its proposed successors in a causal target pass."""
    def __init__(self, model, draft, graph):
        self.target, self.draft = model, draft
        self.propose = getattr(draft, "propose_graph", draft.propose) if graph else draft.propose
        self.limit = min(model.c.indexer_budget, model.c.context)
        self.ids = model.positions.ids.new_empty(draft.width + 1)
        self.pos = torch.empty_like(self.ids)
        self.graphs = {} if graph else None
        # Only one block is in flight, so all graph widths share one FP32 snapshot.
        self.states = [(t, torch.empty_like(t)) for t in model.delta_states()]

    def _record(self, args):
        # Returned callbacks own this graph's history and GDN tensors across replays.
        rewind = [] if len(args[0]) > 1 else None
        if rewind is not None:
            for state, saved in self.states:
                saved.copy_(state)
        return self.target(*args, rewind=rewind), rewind

    def _step(self, ids, start):
        n = len(ids)
        self.ids[:n].copy_(ids)
        self.pos[:n].copy_(self.target.positions.ids[start:start+n])
        limit = dense_limit(start + n, self.limit)
        args = self.ids[:n], self.pos[:n], limit, False, self.draft.layers, True
        if self.graphs is None:
            return self._record(args)
        key = (n, limit)
        if key not in self.graphs:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                result = self._record(args)
            self.graphs[key] = graph, result
        graph, result = self.graphs[key]
        graph.replay()
        return result

    def _verify(self, block, start):
        (predicted, hidden), rewind = self._step(block, start)
        accepted = 1  # The first input is always the previous target decision.
        # Copy decisions only once. The stream can restore state while the host
        # delivers already committed tokens to Edge.
        chosen, proposed = torch.stack((predicted, block)).tolist()
        while accepted < len(block) and chosen[accepted - 1] == proposed[accepted]:
            accepted += 1
        if accepted < len(block):
            # Dense causal KV through the accepted prefix is already valid.
            # Later slots are masked until overwritten by the next block.
            for state, saved in self.states:
                state.copy_(saved)
            for restore in rewind:
                restore(accepted)
        return predicted[:accepted], hidden[:accepted], chosen[:accepted]

    def generate(self, prompt, limit, chunk):
        self.target.reset()
        ids = self.ids.new_tensor(prompt)
        parts = []
        for start in range(0, len(ids), chunk):
            end = min(start + chunk, len(ids))
            pos = self.target.positions.ids[start:end]
            first, features = self.target(ids[start:end], pos, end, False, self.draft.layers, False)
            parts.append(features)
        yield int(first[0])
        if limit == 1:
            return
        hidden = torch.cat(parts)
        shifted = torch.cat((ids[1:], first))
        remain, start = limit - 1, 0
        while remain:
            block = shifted[-1:]
            if remain > 1:
                proposal = self.propose(hidden, shifted, start)
                block = torch.cat((block, proposal))[:remain]
            start += len(shifted)
            shifted, hidden, committed = self._verify(block, start)
            remain -= len(committed)
            yield from committed
