"""Check an Oktin Qwen4 HTTP endpoint. Optional bearer from OKTIN_SMOKE_BEARER."""

import argparse
from contextlib import closing
from http.client import HTTPConnection, HTTPSConnection
import json
import os
import secrets
from time import perf_counter
from urllib.parse import quote, urlsplit

CHAT = "/v1/chat/completions"


def require(ok, message):
    if not ok:
        raise SystemExit("FAIL " + message)


def client(url):
    base = urlsplit(url)
    require(base.scheme in ("http", "https") and base.hostname and not base.username
            and base.path in ("", "/") and not base.query and not base.fragment,
            "use an HTTP(S) origin without /v1")
    connection = HTTPSConnection if base.scheme == "https" else HTTPConnection
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("OKTIN_SMOKE_BEARER")
    if token:
        require(token.isascii() and token.isprintable(), "invalid bearer format")
        headers["Authorization"] = "Bearer " + token

    def request(path, data=None):
        body = json.dumps(data, ensure_ascii=False).encode() if data is not None else None
        with closing(connection(base.hostname, base.port, timeout=1800)) as conn:
            start = perf_counter()
            conn.request("POST" if body else "GET", path, body, headers)
            with conn.getresponse() as response:
                require(response.status == 200, f"{path} HTTP {response.status}")
                if data and data.get("stream"):
                    return stream(response, data, start)
                return json.load(response)

    return request


def prompt(model, text, limit=16, **options):
    return dict(model=model, messages=[dict(role="user", content=text)],
                max_tokens=limit, temperature=0, chat_template_kwargs={"enable_thinking": False},
                **options)


def usage(data, limit):
    p, c = data["prompt_tokens"], data["completion_tokens"]
    require(p > 0 and 0 < c <= limit and p + c == data["total_tokens"], "invalid usage")
    require(not data.get("completion_tokens_details", {}).get("reasoning_tokens"), "thinking on")
    return p, c


def complete(request, data, reason="stop"):
    result = request(CHAT, data)
    require(result["object"] == "chat.completion" and result["model"] == data["model"],
            "invalid chat metadata")
    choice, = result["choices"]
    msg = choice["message"]
    require(choice["finish_reason"] == reason and msg["role"] == "assistant", "bad completion")
    require(not msg.get("reasoning_content"), "unexpected reasoning")
    p, c = usage(result["usage"], data["max_tokens"])
    print(f"chat model={data['model']} prompt={p} completion={c} finish={reason}")
    return msg


def events(response):
    require(response.headers.get_content_type() == "text/event-stream", "expected SSE")
    for line in response:
        require(line.startswith(b"data: ") and response.readline() in (b"\n", b"\r\n"),
                "missing SSE data or event separator")
        payload = line[6:].strip()
        if payload == b"[DONE]":
            require(not response.read(1), "data after [DONE]")
            return
        chunk = json.loads(payload)
        require("error" not in chunk, "stream returned an error")
        yield chunk
    raise SystemExit("FAIL missing SSE [DONE]")


def stream(response, data, start):
    text = []
    first = finish = counts = reason = cached = None
    chunks = events(response)
    head = next(chunks, {})
    require(head.get("choices") and head["choices"][0]["delta"].get("role") == "assistant",
            "expected assistant role")
    for chunk in chunks:
        require(chunk["id"] == head["id"] and chunk["model"] == data["model"]
                and chunk["object"] == "chat.completion.chunk", "invalid SSE metadata")
        require(counts is None, "events after usage")
        if not chunk["choices"]:
            require(finish is not None, "premature stream usage")
            counts = usage(chunk["usage"], data["max_tokens"])
            cached = (chunk["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
            continue
        require(finish is None, "events after finish")
        choice, = chunk["choices"]
        delta = choice["delta"]
        require(not delta.get("reasoning_content"), "unexpected streamed reasoning")
        if delta.get("content"):
            first = first or perf_counter()
            text.append(delta["content"])
        if choice["finish_reason"] is not None:
            reason = choice["finish_reason"]
            finish = perf_counter()
    require(first and finish and counts and reason in ("stop", "length"), "incomplete SSE")
    p, c = counts
    rate = (c - 1) / (finish - first) if finish > first else 0
    print(f"stream model={data['model']} prompt={p} completion={c} finish={reason} "
          f"ttft_ms={(first-start)*1000:.1f} wall_s={perf_counter()-start:.3f} "
          f"decode_tok_s={rate:.2f} cached={cached}", flush=True)
    return "".join(text), reason, p


def streamed(request, model, text, limit=16):
    return request(CHAT, prompt(model, text, limit, stream=True, stream_options={"include_usage": True}))


def tools(request, model):
    weather = dict(name="get_weather", description="Look up current weather in a city",
                   parameters=dict(type="object", required=["city"],
                                   properties={"city": {"type": "string"}}))
    data = prompt(model, 'Call get_weather with city "Paris". Do not answer directly.', 128,
                  tools=[dict(type="function", function=weather)], tool_choice="auto")
    call, = complete(request, data, "tool_calls")["tool_calls"]
    fn = call["function"]
    require(call["id"] and call["type"] == "function" and fn["name"] == weather["name"]
            and json.loads(fn["arguments"]) == {"city": "Paris"}, "wrong tool call")


def retrieval(request, model, target):
    needle = secrets.token_hex(4).upper()

    def question(n):
        filler = " A blue notebook lies on the desk."
        return (f"Read the notes.\n{filler * (n // 2)}\nThe archive code is {needle}.\n"
                f"{filler * (n - n // 2)}\nReply with only the archive code. Copy it exactly.")

    # Keep both filler spans nonempty so newline merges cancel in the slope.
    base = request("/tokenize", prompt(model, question(2)))
    step = request("/tokenize", prompt(model, question(18)))["count"] - base["count"]
    require(128 <= target <= base["max_model_len"] and step > 0, "unsupported --long length")
    size = min(target, base["max_model_len"] - 16)
    n = 2 + (size - base["count"]) * 16 // step
    reply, reason, actual = streamed(request, model, question(n))
    require(abs(actual - target) <= max(32, target // 100), "unexpected prompt length")
    require(reply == needle and reason == "stop", "context retrieval")
    print(f"PASS retrieval target={target} actual={actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model")
    parser.add_argument("--alias")
    parser.add_argument("--bench", action="store_true", help="time three 128-token runs")
    parser.add_argument("--bench-code", action="store_true", help="time three 384-token Python requests")
    parser.add_argument("--long", type=int, metavar="N", help="retrieve a code from ~N prompt tokens")
    parser.add_argument("--tools", action="store_true", help="validate a tool call without executing it")
    args = parser.parse_args()
    request = client(args.url)
    require(request("/health")["status"] == "ok", "health")
    models = [item["id"] for item in request("/v1/models")["data"]]
    require(models, "empty model list")
    model = args.model or models[0]
    for name in dict.fromkeys([model, args.alias or model]):
        require(name in models, f"unlisted model {name}")
        for suffix in dict.fromkeys([quote(name), quote(name, safe="")]):
            require(request("/v1/models/" + suffix)["id"] == name, "model lookup")
    english = complete(request, prompt(model, "Reply with exactly the word BLUE and nothing else."))
    require(english["content"] == "BLUE", f"English response {english['content']!r}")
    russian, reason, _ = streamed(request, args.alias or model,
                                  "Ответь ровно одним словом без кавычек и знаков препинания: Привет")
    print(f"Russian response {russian!r} finish={reason}")
    if args.tools:
        tools(request, model)
    if args.long is not None:
        retrieval(request, model, args.long)
    if args.bench:
        for i in range(3):
            print(f"bench={i+1} ", end="", flush=True)
            streamed(request, model, "List integers 1 through 200 separated by commas. No other text.", 128)
    if args.bench_code:
        for i in range(3):
            text = (f"Problem {i}. Write a full Python async job queue with tests and detailed documentation. "
                    "Include at least 100 lines of code.")
            print(f"code={i} ", end="", flush=True)
            _, stop, _ = streamed(request, model, text, 384)
            require(stop == "length", "short code completion")
    require(russian == "Привет" and reason == "stop", f"Russian response {russian!r}")
    print("PASS")


if __name__ == "__main__":
    main()
