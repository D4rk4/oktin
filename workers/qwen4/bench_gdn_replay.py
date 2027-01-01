"""Layer zero GDN on aligned prompts and recorded Qwen4Exp decode inputs."""
import os
from pathlib import Path
from unittest.mock import patch

import torch

from attention import Delta
from bench_logits import relative
from bench_long import CODE
from model import Mixer
from projections import BlockFP8
from weights import Weights, config, native


def probe(root, source, candidate):
    from gate_math import cute_chunk
    from vllm.third_party.flash_linear_attention.ops.chunk import chunk_gated_delta_rule as fla

    seq = [torch.load(source / f"{n}.pt", weights_only=True) for n in CODE]
    ref = torch.cat([d["attn_out"][1:, 0] for d in seq]).float()
    saved = torch.cat([torch.load(candidate / f"{n}.pt", weights_only=True)["attn_out"][1:, 0]
                       for n in CODE])
    api = native(os.environ["OKTIN_NATIVE"])
    cfg = config(root, 262144)
    with Weights(root) as w:
        table = w.cuda("embed_tokens.weight")
        mix = Mixer(w, "layers.0.attn_hyper_connection.", cfg, api)
        attn = Delta(w, "layers.0.linear_attn.", cfg, api)
    if mix.quantized is None or attn.fp8_in is not None or not attn.fla or attn.fp8_out is not None:
        raise ValueError("use FP8 HC, split BF16 QKVZ, BF16 output and a chunk backend")

    def prefill(ids):
        x = table.index_select(0, torch.tensor(ids, device="cuda"))
        return mix(x[:, None].expand(-1, 4, -1))[0]

    base = seq[0]["prompt"][:131072]
    if any(d["prompt"][:len(base)] != base for d in seq):
        raise ValueError("expected the common 128K prefix")
    prefix = [prefill(base[i:i+4096]) for i in range(0, len(base), 4096)]
    suffix = [prefill(d["prompt"][len(base):]) for d in seq]
    packed = BlockFP8(attn.proj)

    def simulate(chunk, round_state, short_chunk):
        def step(rows):
            result = attn(rows)
            if round_state:
                attn.state.copy_(attn.state.bfloat16())
            return result
        attn.fla = attn.fla[0], chunk
        attn.reset()
        for x in prefix:
            step(x)
        initial = attn.state.clone(), attn.conv.history.clone()
        outs, controls = [], []

        def project(api, x, weight, fp8):
            controls.append(packed(x))
            return bf16(api, x, weight, fp8)

        from projections import output_projection as bf16
        for rows, d in zip(suffix, seq, strict=True):
            attn.state.copy_(initial[0])
            attn.conv.history.copy_(initial[1])
            if short_chunk:
                qkv, _, a, b = attn._inputs(rows)
                attn._prefill(attn.conv(qkv).contiguous(), a, b)
                if round_state:
                    attn.state.copy_(attn.state.bfloat16())
            else:
                step(rows)
            with patch("attention.output_projection", project):
                for x in d["attn_in"][1:, 0].contiguous().cuda().split(1):
                    outs.append(step(x))
        out, alternative = torch.cat(outs).cpu(), torch.cat(controls).cpu()
        print(chunk.__name__, "round", round_state, "short", short_chunk,
              "self", int((out != saved).sum()), "bf16", relative(ref, out),
              "block_fp8", relative(ref, alternative), flush=True)

    for chunk in (cute_chunk, fla):
        simulate(chunk, False, False)
        simulate(chunk, True, False)
    simulate(fla, True, True)


if __name__ == "__main__":
    import sys

    torch.set_num_threads(2)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        probe(Path(os.environ["CK"]), Path(sys.argv[1]), Path(sys.argv[2]))
