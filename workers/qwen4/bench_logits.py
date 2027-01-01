"""Compare unmasked target logits on the same tokens, without a drafter or sampling."""
import argparse
import hashlib
import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch


def replay(initial, length, teacher, step):
    """Row i predicts teacher[i] after consuming exactly teacher[:i]."""
    if not teacher:
        raise ValueError("empty continuation")
    logits = [initial.clone()]
    for pos, token in enumerate(teacher[:-1], length):
        logits.append(step(token, pos).clone())
    return torch.stack(logits)


def compare(reference, candidate, teacher):
    if (reference.ndim != 2 or reference.shape != candidate.shape or reference.size(1) < 2
            or not teacher or len(reference) != len(teacher)
            or not torch.isfinite(reference).all() or not torch.isfinite(candidate).all()
            or reference.argmax(-1).tolist() != list(teacher)):
        raise ValueError("expected aligned full-vocabulary rows and greedy reference tokens")
    ref, got = reference.float(), candidate.float()
    wrong = (ref.argmax(-1) != got.argmax(-1)).nonzero().flatten()
    first = None
    if len(wrong):
        i = int(wrong[0])
        a, b = teacher[i], int(got[i].argmax())
        first = dict(position=i, teacher=a, candidate=b,
                     teacher_rank=1 + int((got[i] > got[i, a]).sum()),
                     teacher_margin=float(ref[i, a] - ref[i, b]),
                     candidate_margin=float(got[i, a] - got[i, b]))
    diff = got - ref
    centered = diff - diff.mean(-1, keepdim=True)
    kl = (ref.softmax(-1) * (ref.log_softmax(-1) - got.log_softmax(-1))).sum(-1)
    k = min(5, ref.size(1))
    top = got.topk(k).indices[:, :, None].eq(ref.topk(k).indices[:, None, :])
    return dict(rows=len(ref), matches=len(ref) - len(wrong), first=first,
                kl=float(kl.mean()), top_k=k, overlap=float(top.any(-1).float().mean()),
                raw_rmse=float(diff.square().mean().sqrt()),
                centered_rmse=float(centered.square().mean().sqrt()))


def prompts(root):
    from bench_long import CODE, TOKEN_DIGEST, cases, prompt
    from codec import Codec
    from weights import config

    codec = Codec(root, os.environ["Q4_ENCODER_SHA256"], config(root, 262144).vocab_size)
    hashes, result = [], {}
    for name, text, _, _ in cases():
        ids = codec.chat(prompt("Qwen/Qwen4-35B-A3B", text)["messages"], enable_thinking=False)
        hashes.append(hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest())
        if name in CODE:
            result[name] = ids
    if hashlib.sha256("".join(hashes).encode()).hexdigest() != TOKEN_DIGEST:
        raise ValueError("token IDs differ from the 14 HTTP fixtures")
    return result


@contextmanager
def boundaries(model):
    """Tap last-token rows without replacing state owners or changing cache keys."""
    from attention import Attention, Delta
    from model import Mixer, MoE

    rows = {}

    def record(key, value):
        rows.setdefault(key, []).append(value[-1].detach().clone())

    def tap(cls, name):
        forward = cls.__call__

        def wrapper(module, x, *args, **kwargs):
            result = forward(module, x, *args, **kwargs)
            if module is model.mixer:
                record("head", result[0])
            elif name:
                record(name + "_in", x)
                record(name + "_out", result)
            return result
        return patch.object(cls, "__call__", wrapper)

    with ExitStack() as stack:
        for cls, key in ((Delta, "attn"), (Attention, "attn"), (MoE, "mlp"), (Mixer, None)):
            stack.enter_context(tap(cls, key))
        yield rows


def relative(ref, got):
    if ref.shape != got.shape or not torch.isfinite(ref).all() or not torch.isfinite(got).all():
        raise ValueError("invalid or unaligned layer samples")
    norm = lambda x: x.float().square().sum((0, -1)).sqrt()
    return (norm(got.float() - ref.float()) / norm(ref).clamp_min(1e-20)).tolist()


def sample(model, cache, ids, tokens, chunk):
    from prefill import prefill

    def step(token, pos):
        positions = model.positions.ids[pos:pos+1]
        return model(positions.new_tensor([token]), positions, pos + 1)

    with boundaries(model) as rows:
        last, _ = prefill(model, ids, chunk, True, cache=cache)
        logits = replay(last, len(ids), tokens, step)
    result = {"logits": logits.cpu()}
    for key, values in rows.items():
        n = len(model.layers) if key != "head" else 1
        result[key] = torch.stack(values[-n*len(tokens):]).view(len(tokens), n, -1).squeeze(1).cpu()
    return result


def measure(model, ref, got):
    from weights import project

    tokens = ref["tokens"]
    full = compare(ref["logits"], got["logits"], tokens)
    rows = ref["head"].cuda()
    # Keep one-row projection geometry even for the same-hidden-state control.
    control = torch.cat([project(model.api, x, model.head, fp32=model.api.indexed_fp32_head)
                         for x in rows.split(1)]).float().cpu()
    head = compare(ref["logits"], control, tokens)
    drift = {key: relative(ref[key], val) for key, val in got.items() if key != "logits"}
    return dict(full=full, same_hidden=head, relative_l2=drift)


def run(root, inputs, source, output):
    from model import Model
    from numerics import configure_reductions
    from prefill import PrefixCache
    from weights import config, native

    configure_reductions(torch.backends.cuda, os.getenv("OKTIN_Q4_STRICT_GEMM", "0"))
    model = Model(root, config(root, 262144), native(os.environ["OKTIN_NATIVE"]))
    cache = PrefixCache(single_tenant=True)
    chunk = int(os.environ["OKTIN_PREFILL_CHUNK"])
    output.mkdir(exist_ok=True)
    for name, ids in inputs.items():
        ref = torch.load(source / f"{name}.pt", map_location="cpu", weights_only=True)
        if ref["prompt"] != ids:
            raise ValueError(f"{name} prompt changed")
        got = sample(model, cache, ids, ref["tokens"], chunk)
        stats = measure(model, ref, got)
        print(name, "cached", cache.hit, stats["full"], stats["same_hidden"], flush=True)
        torch.save(got, output / f"{name}.pt")
        (output / f"{name}.json").write_text(json.dumps(stats, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    root = Path(os.environ["CK"])
    inputs = prompts(root)
    if args.reference is None:
        args.output.write_text(json.dumps(inputs))
        return
    if args.output.resolve() == args.reference.resolve():
        parser.error("keep reference and candidate separate")
    torch.set_num_threads(2)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        run(root, inputs, args.reference, args.output)


if __name__ == "__main__":
    main()
