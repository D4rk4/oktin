"""Compare identical tokens in a 4096-row prefill and its 128-row suffix.

Run as an isolated process with CK, Q4_ENCODER_SHA256 and OKTIN_NATIVE set.
Use --first-layer to include the first GDN and routed MLP. The control
modes change the process-wide PyTorch GEMM settings for this diagnostic only.
"""
import argparse
import json
import os
from pathlib import Path

import torch

from attention import Positions
from bench_long import cases
from codec import Codec
from model import Layer, Mixer
from numerics import configure_reductions
from weights import Weights, config, native


def stages(mixer, x):
    normalized = mixer.normalize(x)
    proj = mixer.padded if mixer.padded is not None and len(x) > 8 else mixer.down
    raw = mixer._project(normalized.flatten(1), proj)[:, :len(mixer.down)]
    down = (raw.float() if mixer.fp32_gates else raw) / mixer.n
    activation, _ = mixer.activate(raw)
    mixed, _ = mixer(x)
    return {"norm": normalized, "down": down, "silu": activation, "mix": mixed}


def compare(a, b):
    a = a[-len(b):]
    return {"different": int((a != b).sum()), "elements": b.numel(),
            "max_abs": float((a.float() - b.float()).abs().max())}


def split_layer(root, c, api, ids):
    """Compare two partitions starting from the same real recurrent state."""
    if c.layer_types[0] != "linear_attention" or 1 in c.ple_layer_ids:
        raise ValueError("the first layer must be GDN without a lexical embedding")
    with Weights(root) as w:
        layer = Layer(w, c, 0, api, Positions(c))
        if not layer.mlp.experts.prefill:
            raise ValueError("use W4A32 on Thor with OKTIN_PREFILL_CHUNK=4096")
        embedding = w.get("embed_tokens.weight")

        def inputs(start):
            rows = torch.tensor(ids[start:start + 4096], dtype=torch.long)
            x = embedding.index_select(0, rows).cuda()
            return x[:, None].expand(-1, c.hc_count, -1)

        # Only GDN and its convolution carry state between layer-0 blocks.
        layer.reset()
        for start in range(0, 126976, 4096):
            layer.attn(layer.a(inputs(start))[0])
        x = inputs(126976)
    state, history = layer.attn.state, layer.attn.conv.history
    initial = state.clone(), history.clone()
    full = layer(x, None, None, None, 131072)
    final = state.clone(), history.clone()
    state.copy_(initial[0])
    history.copy_(initial[1])
    bulk = layer(x[:3968], None, None, None, 130944)
    tail = layer(x[3968:], None, None, None, 131072)
    return {"layer_bulk": compare(full[:3968], bulk), "layer_tail": compare(full, tail),
            "state": compare(final[0], state), "history": compare(final[1], history)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("default", "full-reduction", "lt-full-reduction", "strict", "panel"),
                        default="default")
    parser.add_argument("--first-layer", action="store_true", help="include GDN, experts and state")
    args = parser.parse_args()
    root = Path(os.environ["CK"])
    api = native(os.environ["OKTIN_NATIVE"])
    c = config(root, 262144)
    codec = Codec(root, os.environ["Q4_ENCODER_SHA256"], c.vocab_size)
    text = next(text for name, text, _, _ in cases() if name == "deps")
    ids = codec.chat([{"role": "user", "content": text}], enable_thinking=False)
    if len(ids) != 131167 or c.hidden_size != 2048 or c.hc_count != 4:
        raise ValueError("expected the 35B-A3B checkpoint and the fixed long dependency prompt")
    with Weights(root) as w:
        mixer = Mixer(w, "layers.0.attn_hyper_connection.", c, api)
        rows = torch.tensor(ids[126976:131072], dtype=torch.long)
        x = w.get("embed_tokens.weight").index_select(0, rows).cuda()
    x = x[:, None].expand(-1, c.hc_count, -1)
    if args.mode == "lt-full-reduction":
        torch.backends.cuda.preferred_blas_library("cublaslt")
    if args.mode == "panel":
        api.fixed_hc = True
    elif args.mode == "strict":
        configure_reductions(torch.backends.cuda, "1")
    elif args.mode != "default":
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    full, tail = stages(mixer, x), stages(mixer, x[-128:])
    changes = {key: compare(full[key], tail[key]) for key in full}
    # Use identical inputs to isolate the up projection from earlier rounding.
    y = full["silu"]
    changes["up_same_input"] = compare(mixer._project(y, mixer.up), mixer._project(y[-128:], mixer.up))
    changes["mix_first_3968"] = compare(full["mix"][:3968], mixer(x[:3968])[0])
    if args.mode in ("strict", "panel") and any(v["different"] for v in changes.values()):
        raise AssertionError(changes)
    if args.first_layer:
        layer_changes = split_layer(root, c, api, ids)
        if api.moe_tail and args.mode in ("strict", "panel") and any(
                v["different"] for v in layer_changes.values()):
            raise AssertionError(layer_changes)
        changes.update(layer_changes)
    print(json.dumps({"mode": args.mode, "moe_tail": api.moe_tail, "torch": torch.__version__,
                      "gpu": torch.cuda.get_device_name(), "changes": changes}))


if __name__ == "__main__":
    main()
