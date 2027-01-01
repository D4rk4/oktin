"""One worker owns the KV arrays. Only the exact retained token prefix is reusable."""
import os
from dataclasses import dataclass

import torch


@dataclass
class _Point:
    end: int
    states: tuple
    hidden: torch.Tensor | None
    result: torch.Tensor


class PrefixCache:
    """Keep the last prompt endpoint and up to two aligned restart points."""

    def __init__(self, single_tenant=False, disk=None):
        self.disk = disk
        self.pending = False
        self.single_tenant = single_tenant
        self.hit = 0
        self.key = None
        self.tokens = ()
        self.points = []

    @classmethod
    def from_environment(cls):
        if os.getenv("OKTIN_ZDR_MODE") == "standard" and os.getenv("OKTIN_ALLOW_PREFIX_CACHE") == "1":
            from ssd_prefix import DiskPrefixes
            return cls(single_tenant=os.getenv("OKTIN_PREFIX_CACHE_SINGLE_TENANT") == "1",
                       disk=DiskPrefixes.from_environment())
        return None

    def begin(self, model, prompt, key, chunk):
        self.hit = 0
        tokens = tuple(prompt)
        self.pending = self.pending and key == self.key and tokens == self.tokens
        match = None
        if key == self.key:
            for point in reversed(self.points):
                n = point.end
                if n < len(tokens) and n % chunk:
                    continue
                if n <= len(tokens) and tokens[:n] == self.tokens[:n]:
                    match = point
                    break
        # Generation only writes later KV, raw index and pooled index slots.
        # Discard stale checkpoints before any suffix can overwrite those slots.
        self.points = [p for p in self.points if match and p.end <= match.end]
        if match is None and self.disk is not None:
            match = self.disk.load(model, key, tokens, chunk)
            if match is not None:
                self.points = [match]
        self.key, self.tokens = key, tokens
        if match:
            for dest, saved in zip(model.prefix_states(), match.states, strict=True):
                dest.copy_(saved)
            self.hit = match.end
        return match

    def save(self, model, end, hidden, result):
        del self.points[:-2]
        states = tuple(x.clone() for x in model.prefix_states())
        self.points.append(_Point(end, states, hidden, result))
        self.pending = end == len(self.tokens)

    def flush(self, model):
        if self.disk is not None and self.pending:
            self.pending = not self.disk.save(model, self.key, self.tokens, self.points[-1])


def prefill(model, prompt, chunk, indexed, draft=None, cache=None, tenant=None):
    """Resume only at an original chunk boundary or the exact final token."""
    length = len(prompt)
    layers = draft.layers if draft is not None else None
    window = draft.window - 1 if getattr(draft, "indexed", False) else None
    match = None
    if cache is not None:
        if tenant is None and not cache.single_tenant:
            # Anonymous requests can overwrite every physical slot.
            cache.pending = False
            cache.points.clear()
            cache.key, cache.tokens, cache.hit = None, (), 0
            cache = None
        else:
            match = cache.begin(model, prompt, (tenant, indexed, layers, window, chunk), chunk)
    if not match:
        model.reset()
    elif match.end == length:
        return match.result, match.hidden

    start = match.end if match else 0
    boundary = (length - 1) // chunk * chunk
    # Retain exactly the suffix visible to the first sliding draft query.
    left = max(0, (boundary if cache is not None else length) - window) if window else 0
    parts = [match.hidden] if match and match.hidden is not None else []
    ids = model.positions.ids.new_tensor(prompt[start:])
    for i in range(start, length, chunk):
        end = min(i + chunk, length)
        pos = model.positions.ids[i:end]
        tokens = ids[i-start:end-start]
        # A non-snapshot chunk outside the sliding draft window only supplies
        # state to later tokens. Keep both cache snapshots and the entire tail.
        snapshot = end == length or (cache is not None and end == boundary)
        if (not snapshot and indexed and (draft is None or end <= left)
                and getattr(model, "cache_only", False)):
            model(tokens, pos, end, indexed, kv_only=True)
            continue
        if draft is None:
            result = model(tokens, pos, end, indexed)
        else:
            result, features = model(tokens, pos, end, indexed, layers, False)
            if end > left:
                parts.append(features)
        if snapshot:
            hidden = None
            if parts:
                hidden = torch.cat(parts)
                if window and len(hidden) > window:
                    hidden = hidden[-window:].clone()
                parts = [hidden]
            if cache is not None:
                cache.save(model, end, hidden, result)
    return result, hidden
