"""Replay each MoE and the vocabulary head on saved Qwen4Exp hidden rows."""
import argparse
from copy import copy
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from bench_logits import relative
from bench_long import CODE
from model import MoE, select_experts
from numerics import configure_reductions
from projections import BlockFP8
from screened import ScreenedHead
from weights import Weights, config, native, project


def samples(folder, keys, start=0):
    data = {key: [] for key in keys}
    for name in CODE:
        row = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
        for key in keys:
            data[key].append(row[key][start:])
    return [torch.cat(parts) for parts in data.values()]


def matches(left, right):
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("incompatible vocabulary matrices")
    return int((left.argmax(-1) == right.argmax(-1)).sum())


def first_mixer(weights, api, cfg, source, candidate):
    """Hold embeddings fixed and substitute one HC projection at a time."""
    from gate_math import QuantizedHC, mix
    from model import Mixer

    tokens = []
    for name in CODE:
        ref = torch.load(source / f"{name}.pt", map_location="cpu", weights_only=True)
        tokens.extend(ref["tokens"][:-1])
    target, saved = [samples(folder, ("attn_in",), start=1)[0][:, 0].contiguous().cuda()
                     for folder in (source, candidate)]
    embeddings = weights.get("embed_tokens.weight").index_select(0, torch.tensor(tokens)).cuda()
    layer = Mixer(weights, "layers.0.attn_hyper_connection.", cfg, api)
    if layer.padded is None or layer.quantized is not None:
        raise ValueError("use the BF16 padded HC profile for the projection controls")
    pair = QuantizedHC(layer.padded, layer.up)

    def mixed(row, down, up):
        xn = layer.normalize(row[:, None].expand(-1, 4, -1))
        x = xn.flatten(1)
        low = pair.down(x) if down else layer._project(x, layer.down)
        low, _ = layer.activate(low[:, :len(layer.down)])
        gate = pair.up(low) if up else layer._project(low, layer.up)
        return mix(xn, gate.contiguous())

    for down, up in ((False, False), (True, False), (False, True), (True, True)):
        got = torch.cat([mixed(row, down, up) for row in embeddings.split(1)])
        print(json.dumps(dict(down=down, up=up, relative_l2=relative(target, got),
                              different=int((got != target).sum()),
                              changed_vs_saved=int((got != saved).sum()))), flush=True)


def heads(weights, api, cfg, source, candidate):
    table = weights.cuda("embed_tokens.weight" if cfg.tie_word_embeddings else "lm_head.weight")
    screened = ScreenedHead.from_environment(api, table)
    result = {}
    for folder in (source, candidate):
        rows, raw = samples(folder, ("head", "logits"))
        rows = rows.cuda()
        def apply(fn):
            return torch.cat([fn(x) for x in rows.split(1)]).cpu()
        fp32 = apply(lambda x: project(api, x, table, fp32=True))
        bf16 = apply(lambda x: F.linear(x, table))
        stats = dict(count=len(rows), full_fp32=matches(raw, fp32), full_bf16=matches(raw, bf16),
                     rounded=matches(raw, fp32.bfloat16()), exact_rows=int((raw == bf16).all(1).sum()),
                     ties=int(((raw == raw.amax(1, keepdim=True)).sum(1) > 1).sum()))
        if screened is not None:
            filtered = apply(lambda x: screened.masked_logits(x, fp32=True))
            stats["screened_vs_fp32"] = matches(fp32, filtered)
        result[str(folder)] = stats
    print(json.dumps(result), flush=True)


def routes(mlp, x):
    # Reproduce the worker's one-token router with eight-row padding.
    rows = F.pad(x[:, None], (0, 0, 0, 7))
    logits = torch.cat([F.linear(part, mlp.router[:-1])[:1] for part in rows])
    return select_experts(logits, mlp.k, mlp.renorm, stable=True)[1].sort(-1).values


def shared_control(layer, rows):
    """Keep the original routing and activation while substituting both shared GEMMs."""
    alternate = copy(layer)
    alternate.up = BlockFP8(layer.up)
    alternate.down = BlockFP8(layer.down)
    return torch.cat([alternate(row) for row in rows.split(1)]).cpu()


def experts(weights, api, cfg, source, candidate):
    # The first prediction belongs to a many-token prefill. Only replay
    # decode rows here to preserve both GEMM geometry and expert dispatch.
    inputs, outputs = samples(source, ("mlp_in", "mlp_out"), start=1)
    actual, saved = samples(candidate, ("mlp_in", "mlp_out"), start=1)
    if inputs.shape != actual.shape or inputs.size(1) != cfg.num_hidden_layers:
        raise ValueError("incompatible samples")
    print("decode rows", len(inputs), flush=True)
    for i in range(cfg.num_hidden_layers):
        layer = MoE(weights, f"layers.{i}.mlp.", cfg, api)
        x, y = [t[:, i].contiguous().cuda() for t in (inputs, actual)]
        def replay(rows):
            return torch.cat([layer(row) for row in rows.split(1)]).cpu()
        self_check = replay(y)
        aligned = replay(x)
        shared = aligned if api.fp8_shared else shared_control(layer, x)
        changed = (routes(layer, x) != routes(layer, y)).any(1)
        ref = outputs[:, i]
        print(json.dumps(dict(layer=i, self_mismatches=int((self_check != saved[:, i]).any(1).sum()),
                              route_changes=int(changed.sum()), matched_input=relative(ref, aligned),
                              shared_enabled=api.fp8_shared, shared_fp8=relative(ref, shared),
                              propagated=relative(ref, saved[:, i]))), flush=True)
        del layer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--hc-only", action="store_true", help="replay just the first HC mixer")
    args = parser.parse_args()
    configure_reductions(torch.backends.cuda, os.getenv("OKTIN_Q4_STRICT_GEMM", "0"))
    torch.set_num_threads(2)
    root = Path(os.environ["CK"])
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()), Weights(root) as weights:
        api = native(os.environ["OKTIN_NATIVE"])
        if not (api.split_router and api.w4a4 and api.fp32_gates and api.indexed_fp32_head):
            parser.error("use the split-router W4A4 profile with FP32 gates and logits")
        cfg = config(root, 262144)
        checks = (first_mixer,) if args.hc_only else (heads, experts)
        for check in checks:
            check(weights, api, cfg, args.reference, args.candidate)


if __name__ == "__main__":
    main()
