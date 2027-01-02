"""Exercise a running Qwen3.5 worker with five distinct local screenshots."""

import argparse
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen


def exercise(port, images, check_graphs=False, check_point_loop=False, check_speculative=False):
    endpoint = f"http://127.0.0.1:{port}/v1"
    with urlopen(endpoint + "/models", timeout=5) as response:
        model = json.load(response)["data"][0]["id"]
    data = [base64.b64encode(image.read_bytes()).decode() for image in images]
    assert len(set(data)) == 5, "supply five different screenshots"
    captures = replays = 0

    def ask(index, question="Identify this screen in a few words.", *, hit=False,
            user="test", session="one", prefix="", cache=True):
        nonlocal captures, replays
        content = []
        if prefix:
            content.append({"type": "text", "text": prefix})
        if index is not None:
            url = "data:image/png;base64," + data[index]
            content.append({"type": "image_url", "image_url": {"url": url}})
        content.append({"type": "text", "text": question})
        body = {"model": model, "messages": [{"role": "user", "content": content}],
                "temperature": 0, "max_tokens": 8, "cache_prompt": cache,
                "user": user, "session_id": session}
        request = Request(endpoint + "/chat/completions", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
        timing = result["timings"]
        assert "speculative" not in timing, "ordinary chat must keep its original decode path"
        if check_graphs:
            assert timing["short_q4"]
            captures += timing["decoder_captures"]
            replays += timing["decoder_replays"]
        assert timing["vision_cached"] is hit, (index, hit, timing)
        assert (timing["cache_n"] > 0) is hit
        assert timing["cache_n"] < result["usage"]["prompt_tokens"]
        if hit:
            assert timing["vision_ms"] == 0 and timing["graph_replay"] is None
        return result["choices"][0]["message"]["content"]

    ask(None)
    initial = [ask(i) for i in range(4)]
    assert ask(0, hit=True) == initial[0]
    ask(4)  # 1 is now least recently used.
    assert ask(2, hit=True) == initial[2]
    assert ask(1) == initial[1]
    other = "What text is near the top of the image?"
    cached_answer = ask(1, other, hit=True)
    assert ask(1, other, cache=False) == cached_answer
    assert ask(1) == initial[1]
    ask(1, prefix="Inspect this screenshot. ")
    ask(1, session="two")
    ask(1, session="two", user="other")
    ask(None, session="two", user="other")
    assert ask(1, session="two", user="other") == initial[1]
    if check_graphs:
        assert replays > 0
        print(f"PASS decoder graphs, {captures} captures and {replays} replays")
    if check_point_loop or check_speculative:
        # A point reply has a varying number of digit tokens. The model
        # selects every one of them using the complete vocabulary.
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data[0]}}
        instruction = {"type": "text", "text": 'Locate: the first visible label. Output only JSON '
                       '{"point_2d":[x,y]} with coordinates normalized to 0-1000.'}
        body = {"model": model, "messages": [{"role": "user", "content": [image, instruction]}],
                "temperature": 0, "max_tokens": 36, "grammar": "point_2d"}
        request = Request(endpoint + "/chat/completions", json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
        timing = result["timings"]
        assert "point_2d" in json.loads(result["choices"][0]["message"]["content"])
        if check_point_loop:
            assert timing["fused_head"] and timing["point_launches"] > 0
            assert timing["point_launches"] < result["usage"]["completion_tokens"]
            print("PASS fused point loop", timing["point_launches"], result["usage"]["completion_tokens"])
        if check_speculative:
            stats = timing["speculative"]
            assert 0 <= stats["accepted"] <= stats["proposed"]
            body["speculative"] = False
            request = Request(endpoint + "/chat/completions", json.dumps(body).encode(),
                              {"Content-Type": "application/json"})
            with urlopen(request, timeout=60) as response:
                plain = json.load(response)
            assert "speculative" not in plain["timings"]
            assert plain["choices"] == result["choices"] and plain["usage"] == result["usage"]
            print("PASS speculative and plain point parity", stats)
    print("PASS four-slot LRU, suffix parity, opt-out, prefix, session, user and text reset")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs=5)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--check-graphs", action="store_true")
    parser.add_argument("--check-point-loop", action="store_true")
    parser.add_argument("--check-speculative", action="store_true")
    args = parser.parse_args()
    exercise(args.port, args.images, args.check_graphs, args.check_point_loop, args.check_speculative)
