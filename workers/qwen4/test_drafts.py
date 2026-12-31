"""Compare greedy target and optional drafter paths using the same checkpoint."""
import gc
import os
from copy import copy
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from attention import norm
from codec import Codec
from dflash import confident_prefix
from model import Model
from prefill import PrefixCache, prefill
from run import Engine
from speculative import Greedy, load_draft
from weights import config, native


class Measured(Greedy):
    accepted = attempted = rounds = 0

    def _verify(self, block, start):
        tokens, hidden, committed = super()._verify(block, start)
        self.rounds += 1
        self.attempted += len(block) - 1
        self.accepted += len(tokens) - 1
        return tokens, hidden, committed


def check_replay(model, draft, prompt):
    # Reuse every graph at a new position, with a different previous token.
    # Compare against an uncaptured invocation with the same padded attention
    # shape so a change of SDPA reduction order cannot mask a stale graph input.
    widths = list(range(1, draft.width + 2))
    sizes = [4, *widths, *reversed(widths)]
    ids = model.positions.ids.new_tensor((prompt * (sum(sizes) // len(prompt) + 1))[:sum(sizes)])
    model.reset()
    draft.reset()
    selected, hidden = model(ids, model.positions.ids[:len(ids)], len(ids), False, draft.layers, False)
    shifted = torch.cat((ids[1:], selected))
    start = 0
    for n in sizes:
        end = start + n
        h, tokens = hidden[start:end], shifted[start:end]
        actual = draft.propose_graph(h, tokens, start)
        if start:
            rows = draft.pos[start:end + draft.width + 1]
            expected = confident_prefix(*draft._block(h, tokens[-1:], rows), cutoff=draft.cutoff)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        start = end
    assert set(draft.graphs) == set(widths)
    print("DFlash2 replay matches eager proposals for every accepted length", flush=True)


def check_draft_window(draft):
    """Compare graph replay with linear KV storage across 128K and two full wraps."""
    past, block = draft.window - 1, draft.width + 1
    capacity = past + block
    base = 131072 - past - 3
    sizes = [past, *range(1, block + 1), *([block] * (2 * capacity // block + 1))]
    if not draft.indexed or base < 0 or base + sum(sizes) > draft.limit:
        print("Skipping 128K ring check for a draft without sufficient indexed context", flush=True)
        return
    assert all(len(layer.keys) == capacity for layer in draft.blocks)
    # Keep weights and projection batch shapes identical. The reference cache
    # starts at base, uses contiguous slices and never wraps or reuses slots.
    layers = [copy(layer) for layer in draft.blocks]
    for layer in layers:
        shape = (sum(sizes) + block, layer.nk, layer.d)
        layer.keys, layer.values = layer.kv.new_empty((2, *shape))
    positions = draft.pos[base:base + sum(sizes) + block]
    phase = positions.float()[:, None, None] * draft.inv_freq
    cos, sin = phase.cos().bfloat16(), phase.sin().bfloat16()
    draft.reset()
    start = 0
    for n in sizes:
        end = start + n
        ids = positions[start:end] % len(draft.embed)
        h = draft.embed.index_select(0, ids).repeat(1, len(draft.layers))
        actual = draft.propose_graph(h, ids, base + start)
        context = norm(F.linear(h, draft.fc), draft.hidden_norm, draft.eps)
        x = draft.embed.index_select(0, torch.cat((ids[-1:], draft.masks)))
        rows = draft.pos[start:end + block]
        view = slice(end - past, end + block)
        distance = positions[end:end + block, None] - positions[view]
        mask = (distance >= 0) & (distance < draft.window)
        angles = cos[start:end + block], sin[start:end + block]
        for layer in layers:
            x = layer(x, context, rows, view, angles, mask)
        result = draft.select(norm(x[1:], draft.final_norm, draft.eps), ids[-1:])
        expected = confident_prefix(*result, cutoff=draft.cutoff)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        start = end
    slots = positions[view] % capacity
    for cached, linear in zip(draft.blocks, layers):
        for name in ("keys", "values"):
            torch.testing.assert_close(getattr(cached, name)[slots], getattr(linear, name)[view], rtol=0, atol=0)
    # Cancel and restart with a short suffix in the last legal position.
    # Poisoning all slots detects reads from the preceding request, including
    # masked padding if it accidentally gathers a stale NaN.
    draft.reset()
    before = draft.propose_graph(h, ids, draft.limit - n).clone()
    draft.reset()
    for layer in draft.blocks:
        layer.keys.fill_(torch.nan)
        layer.values.fill_(torch.nan)
    after = draft.propose_graph(h, ids, draft.limit - n)
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    assert torch.isfinite(draft.graphs[n][2][1]).all()
    try:
        draft.propose_graph(h, ids, draft.limit)
    except ValueError:
        pass
    else:
        raise AssertionError("DFlash2 accepted a span outside the configured context")
    print("DFlash2 absolute RoPE and ring KV match linear storage across 128K and two wraps", flush=True)


def check_rows(model, prompt, continuation):
    """Compare the full vocabulary at fixed positions, independent of draft quality."""
    prefix = model.positions.ids.new_tensor(prompt)
    suffix = prefix.new_tensor(continuation[:72])

    def forward(width):
        model.reset()
        pos = model.positions.ids
        model(prefix, pos[:len(prefix)], len(prefix), False)
        result = []
        start = len(prefix)
        for block in suffix.split(width):
            end = start + len(block)
            result.append(model(block, pos[start:end], 512, False, verify=True))
            start = end
        return torch.cat(result)

    single = forward(1)
    for width in (3, 8):
        batch = forward(width)
        different = single.argmax(-1) != batch.argmax(-1)
        kl = torch.nn.functional.kl_div(batch.log_softmax(-1), single.softmax(-1), reduction="batchmean")
        print(f"rows={width} positions={len(single)} changed_top1={different.sum().item()} "
              f"changed_logits={(single != batch).sum().item()} kl={kl.item():.6g}", flush=True)
        assert torch.isfinite(batch).all() and torch.isfinite(single).all()
        if model.api.thor and model.c.hidden_size == 2048 and model.c.hc_count == 4:
            assert not different.any(), "Qwen4 MoE greedy verification changed a code token"


def check_prefix_logits(model, chunk, tokens):
    # A changed last question crosses a bulk boundary. Compare the entire
    # vocabulary, even if a large margin hides logit drift in greedy output.
    first = (tokens * (4096 // len(tokens) + 1))[:4096]
    second = first[:-3] + [(first[-3] + 1) % model.c.vocab_size] + first[:18]
    cache = PrefixCache(True)
    prefill(model, first, chunk, True, cache=cache)
    warm, _ = prefill(model, second, chunk, True, cache=cache)
    warm = warm.clone()
    cold, _ = prefill(model, second, chunk, True, cache=PrefixCache(True))
    assert cache.hit == 3968, cache.hit
    torch.testing.assert_close(warm, cold, rtol=0, atol=0)
    print("PASS 4096 to 4112, cold and cached logits identical")


def check(root, model, api, codec):
    engine = Engine(model)
    engine.warmup()
    source = "\n".join(f"section {i} has label example and priority {i % 5}" for i in range(25))
    if engine.chunk == 4096:
        check_prefix_logits(model, engine.chunk, codec.encode(source))
    cases = {
        "literal": ("Reply with exactly the word BLUE and nothing else.", 2),
        "count": ("List integers 1 through 200 separated by commas. No other text.", 128),
        "code": ("Problem 0. Write a full Python async job queue with tests and detailed documentation. "
                 "Include at least 100 lines of code.", 192),
        "copy": ("Repeat the following lines verbatim without any other text.\n" + source, 192),
    }
    reference = {}
    for mode in ("off", "ngram", "mtp", "dflash2"):
        if mode == "dflash2" and not os.getenv("OKTIN_DFLASH2_DIR"):
            continue
        owner = model
        if mode == "dflash2":
            # Exercise long absolute positions without a 128K target prefill.
            owner = copy(model)
            owner.c = copy(model.c)
            owner.c.context = min(owner.c.max_position_embeddings, 262144)
        draft = load_draft(mode, root, owner, api)
        if mode == "dflash2":
            check_draft_window(draft)
            check_replay(model, draft, codec.encode(source))
        if draft is not None:
            engine.greedy = Measured(model, draft, graph=True)
        for case in ("literal", "count", "code", "copy", "literal"):
            text, size = cases[case]
            prompt = codec.chat([{"role": "user", "content": text}], enable_thinking=False)
            if engine.greedy:
                engine.greedy.accepted = engine.greedy.attempted = engine.greedy.rounds = 0
            tokens = engine.generate(prompt, size, 0, 1, -1, None)
            start = perf_counter()
            ids = [next(tokens)]
            first = perf_counter()
            ids.extend(tokens)
            elapsed = perf_counter() - start
            speed = (size - 1) / (perf_counter() - first)
            expected = reference.setdefault(case, ids)
            match = next((j for j, (a, b) in enumerate(zip(ids, expected)) if a != b), len(ids))
            ratio = (f"{engine.greedy.accepted}/{engine.greedy.attempted}" if draft else "-")
            rounds = engine.greedy.rounds if draft else size - 1
            print(f"{mode} {case} n={size} accepted={ratio} tokens/step={(size-1)/rounds:.2f} target_prefix={match} wall_s={elapsed:.3f}"
                  f" decode={speed:.2f} output={codec.decode(ids)[:30]!r}", flush=True)
            assert len(ids) == size and (case != "literal" or ids == expected)
            if mode == "off" and case == "code":
                check_rows(model, prompt, ids)
        engine.greedy = None
        del draft
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    root = Path(os.environ["CK"])
    api = native(os.environ.get("OKTIN_NATIVE", "../../target/release/examples/libqwen4_native.so"))
    c = config(root, 8192 if os.getenv("OKTIN_PREFILL_CHUNK") == "4096" else 2048)
    codec = Codec(root, os.environ["Q4_ENCODER_SHA256"], c.vocab_size)
    torch.set_num_threads(2)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        check(root, Model(root, c, api), api, codec)
