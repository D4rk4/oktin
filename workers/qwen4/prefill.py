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

    def __init__(self, single_tenant=False):
        self.single_tenant = single_tenant
        self.hit = 0
        self.key = None
        self.tokens = ()
        self.points = []

    @classmethod
    def from_environment(cls):
        if os.getenv("OKTIN_ZDR_MODE") == "standard" and os.getenv("OKTIN_ALLOW_PREFIX_CACHE") == "1":
            return cls(single_tenant=os.getenv("OKTIN_PREFIX_CACHE_SINGLE_TENANT") == "1")
        return None

    def begin(self, model, prompt, key, chunk):
        self.hit = 0
        tokens = tuple(prompt)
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


def prefill(model, prompt, chunk, indexed, draft=None, cache=None, tenant=None):
    """Resume only at an original chunk boundary or the exact final token."""
    length = len(prompt)
    layers = draft.layers if draft is not None else None
    window = draft.window - 1 if getattr(draft, "indexed", False) else None
    # Keep a short restart interval for the last question. The last bulk
    # cut falls one stride before a chunk boundary, so edits can straddle
    # that boundary. Only reuse points from exactly the same bulk layout.
    ratio = getattr(model.c, "indexer_compress_ratio", 1)
    stride = 128 if chunk > 128 and chunk % 128 == 0 and 128 % ratio == 0 else chunk
    boundary = (length - 1) // stride * stride
    bulk = max(0, (boundary + stride) // chunk * chunk - stride) if stride < chunk else 0
    match = None
    if cache is not None:
        if tenant is None and not cache.single_tenant:
            # Anonymous requests can overwrite every physical slot.
            cache.points.clear()
            cache.key, cache.tokens, cache.hit = None, (), 0
            cache = None
        else:
            match = cache.begin(model, prompt, (tenant, indexed, layers, window, chunk, bulk), stride)
    if not match:
        model.reset()
    elif match.end == length:
        return match.result, match.hidden

    start = match.end if match else 0
    # Retain exactly the suffix visible to the first sliding draft query.
    left = max(0, (boundary if cache is not None else length) - window) if window else 0
    parts = [match.hidden] if match and match.hidden is not None else []
    ids = model.positions.ids.new_tensor(prompt[start:])
    i = start
    while i < length:
        end = min(i + chunk, bulk) if i < bulk else min(i + stride, length)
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
        i = end
    return result, hidden
