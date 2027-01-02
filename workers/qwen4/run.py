"""Launch the Qwen4-MoE NVFP4 text engine on one CUDA device."""
import os
import sys
from pathlib import Path

import torch

from codec import Codec, TemplateCodec
from model import Model
from server import serve
from prefill import PrefixCache, prefill
from speculative import Greedy, dense_limit, indexed_limit, load_draft
from numerics import configure_reductions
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
        self.cache = PrefixCache.from_environment()
        self.tenant = None
        self.greedy = Greedy(model, draft, graph) if draft is not None else None
        self.graph = graph
        self.c = model.c
        self.ids = torch.empty(1, device="cuda", dtype=torch.long)
        self.pos = torch.zeros_like(self.ids)
        self.graphs = {}
        self.indexed = True
        self.chunk = int(os.getenv("OKTIN_PREFILL_CHUNK", "128"))
        if self.chunk < 1 or self.chunk > 4096 or self.chunk % self.c.indexer_compress_ratio:
            raise ValueError("the prefill chunk must fit 4096 and align to the QSA block size")

    def warmup(self):
        # Warm up both SDPA and sparse attention outside graph capture.
        api = self.model.api
        if (api.fast_index or api.fast_qsa or api.qk_prep
                or any(getattr(layer.attn, "fla", None) for layer in self.model.layers)):
            self._warm_prefill()
        self.ids.fill_(0)
        for limit in {min(256, self.c.context), self.c.context}:
            for _ in range(2):
                self.model(self.ids, self.pos, limit)
        if self.graph:
            self.indexed = False
            self.decode(0, 0)
        self.model.reset()
        torch.cuda.synchronize()

    def _warm_prefill(self):
        """Compile bulk kernels before serving. Never save a prefix or use request data."""
        p = self.model.positions
        n = min(self.chunk, self.c.context)
        pos = p.ids[:n]
        x = torch.zeros(n, self.c.hidden_size, dtype=torch.bfloat16, device=pos.device)
        seen = set()
        for layer in self.model.layers:
            attn = layer.attn
            if type(attn) in seen:
                continue
            seen.add(type(attn))
            attn(x, pos, p.angles(pos), n)
            if self.model.api.fast_index and hasattr(attn, "_select") and self.c.context >= 4 * 512:
                width = self.c.context // attn.r
                q = x.new_zeros(n, attn.i, attn.j)
                attn._select(q, (pos + 1) // attn.r, width)
        first = self.model.layers[0]
        if getattr(self.model.api, "hc_step", False) and n >= 512 and n % 16 == 0:
            streams, block, scale = first.a.bulk(x[:, None].expand(-1, self.c.hc_count, -1))
            first.b.bulk(streams, block, scale)
            dense = streams.contiguous()
            first.a.bulk(dense, block, scale)
            first.a.bulk(dense)  # Restart after PLE.
            if self.model.api.prefill_io:
                for layer in self.model.layers:
                    if layer.ple is not None:
                        layer.ple(dense, torch.zeros_like(pos))
                        break
        first.mlp(x)
        self.model.reset()

    def decode(self, token, position):
        self.ids.fill_(token)
        self.pos.fill_(position)
        if not self.graph:
            return self.model(self.ids, self.pos, position + 1, self.indexed)
        limit = indexed_limit(position + 1, self.c.context)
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

    @property
    def cached_tokens(self):
        return self.cache.hit if self.cache is not None else 0

    @property
    def draft_tokens(self):
        return self.greedy.draft_tokens if self.greedy else 0

    @property
    def accepted_tokens(self):
        return self.greedy.accepted_tokens if self.greedy else 0

    def generate(self, prompt, max_tokens, temperature, top_p, top_k, seed):
        if not prompt or len(prompt) + max_tokens > self.c.context:
            raise ValueError("invalid sequence length")
        rng = None if seed is None else torch.Generator(device="cuda").manual_seed(seed)
        # A request crossing the budget needs compressed keys from its first token.
        self.indexed = len(prompt) + max_tokens > self.c.indexer_budget
        # Large prefill blocks are useful on the indexed path. Preserve the
        # short-prompt projection shapes and dense draft results.
        chunk = self.chunk if self.indexed or 128 % self.c.indexer_compress_ratio else min(128, self.chunk)
        if self.greedy is not None:
            self.greedy.draft_tokens = self.greedy.accepted_tokens = 0
            draft = self.greedy.draft
            eligible = (not self.indexed or getattr(draft, "indexed", False))
            if temperature == 0 and eligible and len(prompt) + max_tokens <= getattr(draft, "limit", self.c.context):
                yield from self.greedy.generate(prompt, max_tokens, chunk, indexed=self.indexed,
                                                cache=self.cache, tenant=self.tenant)
                return
        logits, _ = prefill(self.model, prompt, chunk, self.indexed, cache=self.cache, tenant=self.tenant)
        for i in range(max_tokens):
            token = sample(logits, temperature, top_p, top_k, rng)
            yield token
            if i + 1 < max_tokens:
                logits = self.decode(token, len(prompt) + i)


def batch_capacity(c):
    if os.getenv("OKTIN_Q4_BATCH", "0") == "0":
        return 0
    if os.environ["OKTIN_Q4_BATCH"] not in ("1", "grouped"):
        raise ValueError("OKTIN_Q4_BATCH must be 0, 1 or grouped")
    capacity = int(os.getenv("OKTIN_MAX_CONCURRENT", "4"))
    maximum = 262144 if os.environ["OKTIN_Q4_BATCH"] == "grouped" else min(2048, c.indexer_budget)
    if not 1 <= capacity <= 16 or not 2 <= c.context <= maximum:
        raise ValueError(f"batch mode requires 1–16 slots and context up to {maximum}")
    if c.model_type not in ("qwen4_moe", "qwen4_moe_text"):
        raise ValueError("batch mode requires Qwen4 MoE")
    if (os.getenv("OKTIN_SPECULATIVE", "off") != "off"
            or os.getenv("OKTIN_ALLOW_PREFIX_CACHE") == "1"
            or os.getenv("OKTIN_Q4_MAPPED_PLE") == "1"):
        raise ValueError("batch mode excludes speculative decoding, prefix caching and mapped PLE")
    return capacity


def main():
    root = Path(os.environ["OKTIN_MODEL_DIR"])
    name = os.environ["OKTIN_MODEL_ID"]
    aliases = os.environ.get("OKTIN_MODEL_ALIASES", "").split()
    if not name or len(set([name, *aliases])) != len(aliases) + 1:
        raise ValueError("model names must be distinct and nonempty")
    c = config(root, int(os.getenv("OKTIN_CONTEXT", "32768")))
    capacity = batch_capacity(c)
    cls = TemplateCodec if c.model_type in ("qwen4_exp", "qwen4_exp_text") else Codec
    codec = cls(root, os.environ["Q4_ENCODER_SHA256"], c.vocab_size)
    configure_reductions(torch.backends.cuda, os.getenv("OKTIN_Q4_STRICT_GEMM", "0"))
    api = native(os.getenv("OKTIN_NATIVE", "/opt/oktin/libqwen4_native.so"))
    torch.set_num_threads(2)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        model = Model(root, c, api)
        mode = os.getenv("OKTIN_SPECULATIVE", "off")
        draft = load_draft(mode, root, model, api)
        # Host gathers cannot be captured in a CUDA graph.
        mapped = any(layer.ple and layer.ple.mapped for layer in model.layers)
        graph = os.getenv("OKTIN_GRAPHS", "1") != "0" and not mapped
        experts = next((layer.mlp.experts.mode for layer in model.layers if hasattr(layer.mlp, "experts")), "dense")
        print(f"experts={experts} mapped_ple={mapped} graphs={graph}", flush=True)
        if capacity:
            # In a checkout continuous/ is a sibling of qwen4/. The image bundles it locally.
            sys.path.append(str(Path(__file__).resolve().parents[1]))
            from batch_model import BatchModel, SerialPrefillBatch
            from batch_server import serve as serve_batch
            adapter = BatchModel if os.environ["OKTIN_Q4_BATCH"] == "grouped" else SerialPrefillBatch
            dense_context = min(c.context, 2048, c.indexer_budget)
            if c.context > dense_context:
                from batch_indexed import LongBatch
                dense = BatchModel(model, capacity, graph, dense_context=dense_context)
                batch = LongBatch(dense, int(os.getenv("OKTIN_PREFILL_CHUNK", "128")))
            else:
                batch = adapter(model, capacity, graph)
            batch.warmup()
            if path := os.environ.get("OKTIN_BATCH_VALIDATE"):
                from batch_validate import validate
                validate(batch, codec, Path(path))
            if path := os.environ.get("OKTIN_BATCH_QUALITY"):
                from bench_batch_quality import evaluate
                evaluate(batch, codec, Path(path))
            if path := os.environ.get("OKTIN_BATCH_CODE_OUTPUT"):
                from bench_batch_quality import code_outputs
                code_outputs(batch, codec, Path(path))
            print(f"ready {name} context={c.context} batch={capacity} dense_pages={batch.pool.num_pages}", flush=True)
            return serve_batch(batch, codec, name, aliases, c.context, capacity)
        engine = Engine(model, graph, draft)
        engine.warmup()
        print(f"ready {name} context={c.context} speculative={mode} allocated={torch.cuda.memory_allocated() / 2**30:.2f} GiB",
              flush=True)
        serve(engine, codec, name, aliases, c.context)


if __name__ == "__main__":
    main()
