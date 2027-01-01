"""Replay HC widths against recorded one-token blocks, including the PLE history."""
import os
import sys
from pathlib import Path
from unittest.mock import patch
import torch

from bench_long import CODE
from bench_parity import host_lexical
from model import Lexical, Mixer
from weights import native, Weights, config


def run(weights, api, cfg, source, candidate):
    from mjolnir.qwen4exp.skinny_gemm import fp8_config
    ids, samples, prompts = [], [], []
    for name in CODE:
        ref = torch.load(source / f"{name}.pt", weights_only=True)
        ids.append(ref["tokens"][:-1])
        prompts.append(ref["prompt"])
        samples.append(torch.load(candidate / f"{name}.pt", weights_only=True))

    def saved(key, i):
        rows = torch.cat([d[key][1:] for d in samples])
        return (rows if i is None else rows[:, i]).contiguous().cuda()

    def compare(mixer, x, key, i):
        def mix(n):
            values, scales = zip(*(mixer(row) for row in x.split(n)))
            return torch.cat(values), (torch.cat(scales) if scales[0] is not None else x.new_zeros(len(x), 1))
        a, s = mix(1)
        # Reproduce the original width-dependent split-K decision, keeping
        # the caller's inputs and all other component outputs fixed.
        with patch("mjolnir.qwen4exp.skinny_gemm.fp8_config", lambda n, k, m: fp8_config(n, k, 8)):
            b, t = mix(8)
        bad = (a != saved(key, i)).flatten(1).any(1)
        changed = (a != b).flatten(1).any(1) | (s != t).flatten(1).any(1)
        count = int((valid & changed).sum())
        c, r = mix(8)
        left = int((valid & ((a != c).flatten(1).any(1) | (s != r).flatten(1).any(1))).sum())
        print(i, key, int(valid.sum()), int((valid & bad).sum()), count, left, flush=True)
        if left or (valid & bad).any():
            raise AssertionError(f"unmatched HC rows at {i} {key}")
        return s

    tokens = torch.tensor(ids)
    x = weights.get("embed_tokens.weight").index_select(0, tokens.flatten()).cuda()[:, None].expand(-1, 4, -1)
    valid = torch.ones(len(x), device=x.device, dtype=torch.bool)
    for i in range(cfg.num_hidden_layers):
        prefix = f"layers.{i}."
        if i + 1 in cfg.ple_layer_ids:
            # Token history is known. Discard rows that depend on the missing
            # prefill convolution history, including in all later mixers.
            with patch.object(Lexical, "_load", host_lexical):
                ple = Lexical(weights, prefix + "ple.", cfg, api)
            after = []
            for j, part in enumerate(x.chunk(len(ids))):
                ple.reset()
                ple.prev.copy_(tokens.new_tensor(prompts[j][-len(ple.prev):]))
                rows = tokens[j].cuda()
                for row, token in zip(part.split(1), rows.split(1), strict=True):
                    after.append(ple(row, token))
                valid.view(len(ids), -1)[j, :len(ple.conv.history)] = False
            x = torch.cat(after)
        for label, key in (("attn", "attn"), ("mlp", "mlp")):
            mixer = Mixer(weights, prefix + label + "_hyper_connection.", cfg, api)
            s = compare(mixer, x, key + "_in", i)
            x = mixer.combine(x, saved(key + "_out", i), s)
    compare(Mixer(weights, "hyper_connection_mixer.", cfg, api, inject=False), x, "head", None)


if __name__ == "__main__":
    root = Path(os.environ["CK"])
    torch.set_num_threads(2)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()), Weights(root) as weights:
        run(weights, native(os.environ["OKTIN_NATIVE"]), config(root, 262144),
            Path(sys.argv[1]), Path(sys.argv[2]))
