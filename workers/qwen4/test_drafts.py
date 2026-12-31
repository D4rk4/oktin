"""Compare greedy target and optional drafter paths using the same checkpoint."""
import gc
import os
from pathlib import Path
from time import perf_counter

import torch

from codec import Codec
from model import Model
from run import Engine
from speculative import Greedy, load_draft
from weights import config, native


class Measured(Greedy):
    accepted = attempted = 0

    def _verify(self, block, start):
        tokens, hidden = super()._verify(block, start)
        self.attempted += len(block) - 1
        self.accepted += len(tokens) - 1
        return tokens, hidden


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
        if draft is not None:
            engine.greedy = Measured(model, draft, graph=True)
        for case in ("literal", "count", "code", "copy", "literal"):
            text, size = cases[case]
            prompt = codec.chat([{"role": "user", "content": text}], enable_thinking=False)
            if engine.greedy:
                engine.greedy.accepted = engine.greedy.attempted = 0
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
            print(f"{mode} {case} n={size} accepted={ratio} target_prefix={match} wall_s={elapsed:.3f}"
                  f" decode={speed:.2f} output={codec.decode(ids)[:30]!r}", flush=True)
            assert len(ids) == size and (case != "literal" or ids == expected)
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
