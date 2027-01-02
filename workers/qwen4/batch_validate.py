"""Small deterministic real-checkpoint probes, run before advertising readiness."""

import json
import torch
from prefill import prefill
from speculative import dense_limit


def _serial(model, prompts, steps):
    """Independent ordinary single-sequence prefill and continuation."""
    sequences = []
    for prompt in prompts:
        x, _ = prefill(model, prompt, 128, False)
        result = [x.float()]
        for i in range(steps):
            token = result[-1].argmax().view(1)
            offset = len(prompt) + i
            pos = model.positions.ids[offset : offset + 1]
            limit = dense_limit(offset + 1, model.c.context)
            result.append(model(token, pos, limit, False).float())
        sequences.append(torch.stack(result))
    return torch.stack(sequences).transpose(0, 1).contiguous()


def _group(batch, prompts, slots, forced):
    lengths = [len(p) for p in prompts]
    try:
        results = [batch.prefill_logits(prompts, slots).float()]
        for step, tokens in enumerate(forced):
            scores = batch.decode(tokens, [n + step for n in lengths], slots, logits=True)
            results.append(scores)
        return torch.stack(results)
    finally:
        for slot in slots:
            batch.release(slot)


def compare(ref, got):
    if not torch.isfinite(got).all().item():
        raise ValueError("nonfinite model output")
    similarity = torch.nn.functional.cosine_similarity(ref, got, dim=-1)
    decisions = ref.argmax(-1) == got.argmax(-1)
    return dict(
        count=decisions.numel(),
        equal=int(decisions.sum()),
        first_logits_equal=int((ref[0] == got[0]).all(dim=-1).sum()),
        top1_by_step=decisions.sum(dim=1).tolist(),
        min_cosine=float(similarity.min()),
        mean_cosine=float(similarity.mean()),
    )


def validate(batch, codec, path):
    n = batch.pool.capacity
    prompts = [
        codec.chat(
            [
                dict(
                    role="user",
                    content=f"Count by {i + 1} starting at {i + 2}. " + "Continue this list. " * (1 + i % 4),
                )
            ],
            enable_thinking=False,
        )
        for i in range(n)
    ]
    if max(map(len, prompts)) + 4 > batch.pool.context:
        raise ValueError("validation needs a larger context")
    baseline = _serial(batch.model, prompts, 3)
    records = []
    for b in [w for w in batch.pool.widths if w <= n]:
        ref = baseline[:, :b]
        forced = ref[:-1].argmax(-1).tolist()
        slots = list(range(b))
        got = _group(batch, prompts[:b], slots, forced)
        # Reallocate pages and change both the row order and the physical slot.
        replay = _group(batch, prompts[:b][::-1], slots, [row[::-1] for row in forced]).flip(1)
        record = dict(width=b, serial=compare(ref, got), reordered=compare(got, replay))
        print("batch_check", json.dumps(record), flush=True)
        records.append(record)
    path.write_text(json.dumps(records, indent=2))
    if any(r["reordered"]["equal"] != r["reordered"]["count"] for r in records):
        raise ValueError("row reordering altered greedy output")
    if any(r["serial"]["top1_by_step"][0] != r["width"] for r in records):
        raise ValueError("first greedy token differs from serial prefill")
    if len(batch.pool.free) != n * batch.pool.stride:
        raise ValueError("page leak")
