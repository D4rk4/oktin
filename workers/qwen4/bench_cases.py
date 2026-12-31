"""Emit 400 synthetic test cases or score one complete sandbox run.

Use a separate sandbox for candidate code. This module never executes model output.
"""
import argparse
import json
import random
import re
from pathlib import Path


def paint(rng):
    records = [
        [], [[1, 4, 0], [4, 7, 0]], [[1, 3, 1], [9, 12, 1]],
        [[2, 7, 1], [1, 8, 2], [5, 6, 0]], [[-10**12, 10**12, 2], [0, 2, 1]],
        [[1, 2, 1], [2, 2, 0], [4, 3, 1]],
    ]
    records.extend([[rng.randrange(-12, 13), rng.randrange(-12, 13), rng.randrange(3)]
                    for _ in range(rng.randrange(20))] for _ in range(94))
    for record in records:
        endpoints = sorted({x for interval in record for x in interval[:2]})
        out = []
        for a, b in zip(endpoints, endpoints[1:]):
            label = next((v for x, y, v in reversed(record) if x <= a and b <= y), None)
            if label is None:
                continue
            if out and out[-1][1] == a and out[-1][2] == label:
                out[-1][1] = b
            else:
                out.append([a, b, label])
        yield [record], out


def deps(rng):
    names = list("abcdefghi")
    samples = [
        ({}, []), ({}, ["x", "x"]), ({"a": ["a"]}, ["a"]), ({"a": ["a"]}, ["z"]),
        ({"a": ["b", "b"], "b": ["c"]}, ["a", "b", "b"]), ({"a": ["b"], "b": ["a"]}, ["a"]),
    ]
    samples.extend(({x: rng.choices(names, k=rng.randrange(4)) for x in names[:7]},
                    rng.choices(names, k=rng.randrange(5))) for _ in range(93))
    for graph, targets in samples:
        need = set(targets)
        for _ in names:
            need.update([p for x in need for p in graph.get(x, [])])
        out = []
        while need:
            row = sorted(x for x in need if not need.intersection(graph.get(x, [])))
            if not row:
                out = None
                break
            need.difference_update(row)
            out.append(row)
        yield [graph, targets], out
    chain = {str(i): [str(i - 1)] for i in range(1, 2700)}
    yield [chain, ["2699"]], [[str(i)] for i in range(2700)]


def log(rng):
    samples = [
        [], ["a="], ["x=", "\\"], ["\\", "=", "x=abc", ";", "b", "=", "1"],
        [";a=1;a=2;;x;=v"], ["a=\\", ";\\\\", ";b=xy=xx;"],
    ]
    samples.extend(["".join(rng.choices("a b;=\\=xy", k=rng.randrange(15)))
                    for _ in range(rng.randrange(1, 14))] for _ in range(94))
    for chunks in samples:
        out, buf, split = {}, [], None
        for symbol in re.findall(r"\\[\s\S]|[\s\S]", "".join(chunks)) + [";"]:
            if symbol == ";":
                if split:
                    out.setdefault("".join(buf[:split]), []).append("".join(buf[split:]))
                buf, split = [], None
            elif symbol == "=" and split is None:
                split = len(buf)
            else:
                buf.append(symbol[-1])
        yield [chunks], out


def limit(rng):
    for _ in range(100):
        cap, window = rng.randrange(5), rng.randrange(1, 11)
        times = sorted(rng.choices(range(24), k=rng.randrange(1, 120)))
        events = [[t, rng.choice("abc"), rng.randrange(10)] for t in times]
        seen, out = {}, []
        for t, user, key in events:
            if (user, key) not in seen:
                used = sum(u == user and ok and a > t - window
                           for (u, _), (a, ok) in seen.items())
                seen[user, key] = t, used < cap
            out.append(seen[user, key][1])
        yield [events, cap, window], out


FLOOR = 320


def cases():
    rng = random.Random(74113)
    for task in (paint, deps, log, limit):
        for index, (args, answer) in enumerate(task(rng)):
            yield task.__name__, index, args, answer


def score(lines):
    """Read one ordered sandbox run. A missing third field explicitly marks an error."""
    passed = {}
    for (task, index, _, answer), line in zip(cases(), lines, strict=True):
        row = json.loads(line)
        if (not isinstance(row, list) or len(row) not in (2, 3) or type(row[1]) is not int
                or row[:2] != [task, index]):
            raise ValueError(f"expected a result for {task} case {index}")
        # Keep JSON booleans distinct from numbers and errors distinct from null.
        correct = len(row) == 3 and json.dumps(row[2], sort_keys=True) == json.dumps(answer, sort_keys=True)
        passed[task] = passed.get(task, 0) + int(correct)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path,
                        help="read sandbox JSONL rows [task, zero-based index, result] or [task, index] on error")
    args = parser.parse_args()
    if args.score is None:
        for task, _, inputs, answer in cases():
            print(json.dumps([task, inputs, answer]))
        return
    try:
        with args.score.open(encoding="utf-8") as lines:
            counts = score(lines)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    total = sum(counts.values())
    print(json.dumps({**counts, "total": total, "required": FLOOR, "passed": total >= FLOOR}))
    return int(total < FLOOR)


if __name__ == "__main__":
    raise SystemExit(main())
