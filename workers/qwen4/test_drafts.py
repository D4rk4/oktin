"""Compare greedy target and optional drafter paths using the same checkpoint."""
import gc
import os
from pathlib import Path
from time import perf_counter

import torch

from codec import Codec
from dflash import confident_prefix
from model import Model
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


def check(root, model, api, codec):
    engine = Engine(model)
    engine.warmup()
    source = "\n".join(f"section {i} has label example and priority {i % 5}" for i in range(25))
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
        draft = load_draft(mode, root, model, api)
        if mode == "dflash2":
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
    c = config(root, 2048)
    codec = Codec(root, os.environ["Q4_ENCODER_SHA256"], c.vocab_size)
    torch.set_num_threads(2)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        check(root, Model(root, c, api), api, codec)
