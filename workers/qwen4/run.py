"""Launch the Qwen4-MoE NVFP4 text engine on one CUDA device."""
import os
from pathlib import Path

import torch

from codec import Codec
from model import Model
from server import serve
from speculative import Greedy, dense_limit, load_draft
from weights import config, native


def sample(logits, temperature, p, k, generator):
    if temperature == 0:
        return int(logits.argmax())
    if 0 < k < len(logits):
        values, ids = logits.topk(k)
    elif p < 1:
        values, ids = logits.sort(descending=True)
    else:
        values, ids = logits, None
    probs = (values / temperature).softmax(-1)
    if p < 1:
        probs = probs.masked_fill(probs.cumsum(0) - probs >= p, 0)
    choice = torch.multinomial(probs, 1, generator=generator)
    return int(ids[choice] if ids is not None else choice)


class Engine:
    """One sequence owns the mutable caches until its generator is closed."""
    def __init__(self, model, graph=True, draft=None):
        self.model = model
        self.greedy = Greedy(model, draft, graph) if draft is not None else None
        self.graph = graph
        self.c = model.c
        self.ids = torch.empty(1, device="cuda", dtype=torch.long)
        self.pos = torch.zeros_like(self.ids)
        self.graphs = {}
        self.indexed = True
        self.chunk = int(os.getenv("OKTIN_PREFILL_CHUNK", "128"))
        if self.chunk < 1 or self.chunk > 1024 or self.chunk % self.c.indexer_compress_ratio:
            raise ValueError("the prefill chunk must fit 1024 and align to the QSA block size")

    def warmup(self):
        # Warm up both SDPA and sparse attention outside graph capture.
        self.ids.fill_(0)
        for limit in {min(256, self.c.context), self.c.context}:
            for _ in range(2):
                self.model(self.ids, self.pos, limit)
        if self.graph:
            self.indexed = False
            self.decode(0, 0)
        self.model.reset()
        torch.cuda.synchronize()

    def decode(self, token, position):
        self.ids.fill_(token)
        self.pos.fill_(position)
        if not self.graph:
            return self.model(self.ids, self.pos, position + 1, self.indexed)
        limit = min(self.c.context, max(256, 1 << position.bit_length()))
        if not self.indexed:
            limit = dense_limit(position + 1, min(self.c.context, self.c.indexer_budget))
        key = (limit, self.indexed)
        if key not in self.graphs:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                logits = self.model(self.ids, self.pos, limit, self.indexed)
            self.graphs[key] = graph, logits
        graph, logits = self.graphs[key]
        graph.replay()
        return logits

    def prefill(self, prompt):
        self.model.reset()
        ids = torch.tensor(prompt, device="cuda", dtype=torch.long)
        for start in range(0, len(prompt), self.chunk):
            end = min(start + self.chunk, len(prompt))
            positions = self.model.positions.ids[start:end]
            logits = self.model(ids[start:end], positions, end, self.indexed)
        return logits

    def generate(self, prompt, max_tokens, temperature, top_p, top_k, seed):
        if not prompt or len(prompt) + max_tokens > self.c.context:
            raise ValueError("invalid sequence length")
        rng = None if seed is None else torch.Generator(device="cuda").manual_seed(seed)
        # A request crossing the budget needs compressed keys from its first token.
        self.indexed = len(prompt) + max_tokens > self.c.indexer_budget
        if self.greedy is not None and not self.indexed and temperature == 0:
            yield from self.greedy.generate(prompt, max_tokens, self.chunk)
            return
        logits = self.prefill(prompt)
        for i in range(max_tokens):
            if i:
                logits = self.decode(token, len(prompt) + i - 1)
            token = sample(logits, temperature, top_p, top_k, rng)
            yield token


def main():
    root = Path(os.environ["OKTIN_MODEL_DIR"])
    name = os.environ["OKTIN_MODEL_ID"]
    aliases = os.environ.get("OKTIN_MODEL_ALIASES", "").split()
    if not name or len(set([name, *aliases])) != len(aliases) + 1:
        raise ValueError("model names must be distinct and nonempty")
    c = config(root, int(os.getenv("OKTIN_CONTEXT", "32768")))
    codec = Codec(root, os.environ["Q4_ENCODER_SHA256"], c.vocab_size)
    api = native(os.getenv("OKTIN_NATIVE", "/opt/oktin/libqwen4_native.so"))
    torch.set_num_threads(2)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        model = Model(root, c, api)
        mode = os.getenv("OKTIN_SPECULATIVE", "off")
        draft = load_draft(mode, root, model, api)
        engine = Engine(model, os.getenv("OKTIN_GRAPHS", "1") != "0", draft)
        engine.warmup()
        print(f"ready {name} context={c.context} speculative={mode} allocated={torch.cuda.memory_allocated() / 2**30:.2f} GiB",
              flush=True)
        serve(engine, codec, name, aliases, c.context)


if __name__ == "__main__":
    main()
