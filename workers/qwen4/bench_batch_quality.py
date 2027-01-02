"""Compare independent greedy continuations against the serial worker on one checkpoint."""

from itertools import zip_longest
import json

from bench_long import cases
from prefill import prefill
from speculative import dense_limit, indexed_limit


def workloads():
    # Different answers at different offsets expose cross-slot leakage.
    for lines in (48, 350):
        group = []
        for i, key in enumerate(("MANGO", "CEDAR", "PEAR", "OLIVE")):
            records = [f"Box {j} contains {j % 17} pencils." for j in range(lines)]
            records.insert((i + 1) * lines // 5, f"The only dispatch word is {key}.")
            text = "\n".join(records) + "\nWhat is the dispatch word? Reply with that word alone."
            group.append((f"box-{lines}-{i}", text, 12, key))
        yield group
    yield [
        (
            f"list-{i}",
            "A quiet forest. " * 1024
            + f"List the first 100 multiples of {i + 2}, separated by commas. Start at {i + 2}.",
            64,
            None,
        )
        for i in range(4)
    ]
    yield [
        (name, text, min(32, limit), expected)
        for name, text, limit, expected in cases()
        if name in ("orbit", "archive", "shelf38", "shelf3125")
    ]


def serial(model, prompt, limit, eos, chunk, graphs):
    indexed = len(prompt) + limit > model.c.indexer_budget
    scores, _ = prefill(model, prompt, chunk if indexed else min(chunk, 128), indexed)
    ids = []
    for step in range(limit):
        token = int(scores.argmax())
        ids.append(token)
        if token in eos or step + 1 == limit:
            break
        pos = len(prompt) + step
        span = pos + 1
        if graphs:
            span = (
                indexed_limit(span, model.c.context)
                if indexed
                else dense_limit(span, min(model.c.indexer_budget, model.c.context))
            )
        scores = model(
            model.positions.ids.new_tensor([token]), model.positions.ids[pos : pos + 1], span, indexed
        )
    return ids


def concurrent(batch, prompts, limits, eos, slots):
    """Use each row's own token, including when a peer reaches EOS first."""
    generated = [[] for _ in slots]
    active = list(range(len(slots)))
    try:
        tokens = batch.prefill_requests(prompts, slots, limits)
        while active:
            remaining = []
            for i, token in zip(active, tokens, strict=True):
                generated[i].append(token)
                if token not in eos and len(generated[i]) < limits[i]:
                    remaining.append(i)
                else:
                    batch.release(slots[i])
            active = remaining
            if active:
                tokens = batch.decode(
                    [generated[i][-1] for i in active],
                    [len(prompts[i]) + len(generated[i]) - 1 for i in active],
                    [slots[i] for i in active],
                )
        return generated
    finally:
        for i in active:
            batch.release(slots[i])


def compare_ids(reference, actual):
    mismatch = next((i for i, (a, b) in enumerate(zip_longest(reference, actual)) if a != b), None)
    return dict(
        reference_tokens=len(reference),
        grouped_tokens=len(actual),
        first_mismatch=mismatch,
        exact=mismatch is None,
    )


def evaluate(batch, codec, path):
    results = []
    if batch.pool.capacity < 4 or getattr(batch, "context", 0) < 262144:
        raise ValueError("quality comparison requires four slots and the 262144-context profile")
    for group in workloads():
        prompts = [
            codec.chat([dict(role="user", content=text)], enable_thinking=False) for _, text, _, _ in group
        ]
        limits = [n for _, _, n, _ in group]
        if any(len(p) + n > batch.context for p, n in zip(prompts, limits)):
            raise ValueError("quality workload exceeds the configured context")
        refs = [
            serial(batch.model, p, n, codec.eos, batch.indexed.chunk, batch.indexed.capture)
            for p, n in zip(prompts, limits)
        ]
        got = concurrent(batch, prompts, limits, codec.eos, [3, 0, 2, 1])
        for (name, _, _, expected), prompt, ref, out in zip(group, prompts, refs, got, strict=True):
            record = dict(case=name, prompt_tokens=len(prompt), **compare_ids(ref, out))
            if expected is not None:
                for key, ids in (("reference", ref), ("grouped", out)):
                    value = codec.decode([t for t in ids if t not in codec.eos]).strip()
                    record[key + "_correct"] = (value.splitlines() or [""])[0].strip() == expected
            results.append(record)
            print("quality", json.dumps(record), flush=True)
        path.write_text(json.dumps(results, indent=2) + "\n")
    return results


def code_outputs(batch, codec, path):
    """Emit the existing programming workloads for separate sandbox scoring."""
    import hashlib
    from bench_long import CODE, TOKEN_DIGEST

    if batch.pool.capacity < 4 or getattr(batch, "context", 0) < 262144:
        raise ValueError("the code workload needs four slots and the 262144-context profile")
    digests, programs = [], []
    for name, text, limit, _ in cases():
        prompt = codec.chat([dict(role="user", content=text)], enable_thinking=False)
        digests.append(hashlib.sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest())
        if name in CODE:
            programs.append((name, prompt, limit))
    if hashlib.sha256("".join(digests).encode()).hexdigest() != TOKEN_DIGEST:
        raise ValueError("token IDs differ from the programming reference")
    names, prompts, limits = zip(*programs)
    answers = concurrent(batch, prompts, limits, codec.eos, [0, 1, 2, 3])
    with path.open("w", encoding="utf-8") as file:
        for name, ids, prompt in zip(names, answers, prompts, strict=True):
            text = codec.decode([t for t in ids if t not in codec.eos])
            print(json.dumps([name, dict(prompt=len(prompt), n=len(ids), out=text)]), file=file)
