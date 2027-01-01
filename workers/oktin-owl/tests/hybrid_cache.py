"""Exercise a running Qwen3.5 worker with five distinct local screenshots."""

import argparse
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen


def exercise(port, images):
    endpoint = f"http://127.0.0.1:{port}/v1"
    with urlopen(endpoint + "/models", timeout=5) as response:
        model = json.load(response)["data"][0]["id"]
    data = [base64.b64encode(image.read_bytes()).decode() for image in images]
    assert len(set(data)) == 5, "supply five different screenshots"

    def ask(index, question="Identify this screen in a few words.", *, hit=False,
            user="test", session="one", prefix="", cache=True):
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
    print("PASS four-slot LRU, suffix parity, opt-out, prefix, session, user and text reset")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs=5)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    exercise(args.port, args.images)
