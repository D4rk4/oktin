"""Time the fixed 128K orbit HTTP request; emit one JSON record per process."""
import argparse
from contextlib import closing
import hashlib
from http.client import HTTPConnection, HTTPSConnection, HTTPException
import json
import os
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

from bench_long import cases
from smoke import CHAT, events, prompt


PROMPT_TOKENS = 131072
PROMPT_SHA256 = "9f9987004b4a3ae8f7c6313ea1f6819e92df13b7e9397405a2d7b01b0a7ed314"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def orbit(path):
    if path and path.exists():
        raw = path.read_bytes()
    else:
        raw = next(text for name, text, _, _ in cases() if name == "orbit").encode("utf-8")
        if path:
            try:
                with path.open("xb") as output:
                    output.write(raw)
            except FileExistsError:
                raw = path.read_bytes()
    if sha256(raw) != PROMPT_SHA256:
        raise ValueError("orbit fixture SHA-256 differs from the reference")
    return raw.decode("utf-8")


def origin(url):
    base = urlsplit(url)
    if (base.scheme not in ("http", "https") or not base.hostname or base.username
            or base.path not in ("", "/") or base.query or base.fragment):
        raise ValueError("use an HTTP(S) origin without /v1")
    return base


def request_headers():
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("OKTIN_SMOKE_BEARER")
    if token:
        if not token.isascii() or not token.isprintable():
            raise ValueError("invalid bearer format")
        headers["Authorization"] = "Bearer " + token
    return headers


def endpoint(url):
    base = origin(url)
    connection = HTTPSConnection if base.scheme == "https" else HTTPConnection
    return connection(base.hostname, base.port, timeout=1800), request_headers()


def prompt_counts(usage, expected_cached):
    p = usage.get("prompt_tokens")
    if type(p) is not int or p != PROMPT_TOKENS:
        raise ValueError(f"expected {PROMPT_TOKENS} prompt tokens, got {p!r}")
    details = usage.get("prompt_tokens_details") or {}
    if not isinstance(details, dict):
        raise ValueError("invalid prompt token details")
    cached = details.get("cached_tokens")
    if type(cached) is not int or not 0 <= cached <= p:
        raise ValueError(f"invalid or missing cached tokens: {cached!r}")
    if expected_cached is not None and cached != expected_cached:
        raise ValueError(f"expected {expected_cached} cached tokens, got {cached}")
    return p, cached


def completion_count(usage, limit, p):
    c = usage.get("completion_tokens")
    if type(c) is not int or not 0 < c <= limit or usage.get("total_tokens") != p + c:
        raise ValueError("invalid completion or total token count")
    completion = usage.get("completion_tokens_details") or {}
    if not isinstance(completion, dict):
        raise ValueError("invalid completion token details")
    if completion.get("reasoning_tokens", 0):
        raise ValueError("unexpected reasoning tokens")
    return c


def verify_usage(usage, limit, expected_cached):
    if not isinstance(usage, dict):
        raise ValueError("missing final SSE usage")
    p, cached = prompt_counts(usage, expected_cached)
    c = completion_count(usage, limit, p)
    return p, cached, c


def parse_event(chunk, model, usage_seen):
    if chunk.get("model") != model:
        raise ValueError("stream model differs from request")
    choices = chunk.get("choices")
    if usage_seen:
        raise ValueError("events after usage")
    if choices == []:
        return None, None, True, chunk.get("usage")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("invalid SSE choices")
    choice = choices[0]
    delta = choice.get("delta", {})
    if delta.get("reasoning_content"):
        raise ValueError("unexpected streamed reasoning")
    content = delta.get("content")
    if content is not None and not isinstance(content, str):
        raise ValueError("invalid streamed content")
    return content, choice.get("finish_reason"), False, None


def consume(response, result, start):
    parts = []
    first = finish = usage = None
    usage_seen = False
    try:
        for chunk in events(response):
            content, reason, is_usage, event_usage = parse_event(chunk, result["model"], usage_seen)
            if is_usage:
                usage_seen = True
                usage = event_usage
                result["usage"] = usage
                continue
            if content:
                if first is None:
                    first = perf_counter()
                    result["ttft_seconds"] = first - start
                parts.append(content)
            if reason is not None:
                finish = reason
                result["finish_reason"] = finish
        if first is None or finish not in ("stop", "length"):
            raise ValueError("incomplete SSE content or finish")
        return usage
    finally:
        answer = "".join(parts)
        result["answer_sha256"] = sha256(answer.encode("utf-8"))
        result["answer_excerpt"] = answer[:256]
        result["orbit_match"] = bool(answer) and answer.splitlines()[0].strip() == "XQT84P9K"


def measure(args, result):
    text = orbit(args.prompt_file)
    data = prompt(args.model, text, args.max_tokens, stream=True, stream_options={"include_usage": True})
    body = json.dumps(data, separators=(",", ":")).encode("utf-8")
    result.update(prompt_sha256=sha256(text.encode("utf-8")), body_sha256=sha256(body))
    conn, headers = endpoint(args.url)
    with closing(conn):
        start = perf_counter()
        try:
            conn.request("POST", CHAT, body, headers)
            with conn.getresponse() as response:
                result["http_status"] = response.status
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status}")
                usage = consume(response, result, start)
            result["prompt_tokens"], result["cached_tokens"], result["completion_tokens"] = verify_usage(
                usage, args.max_tokens, args.expect_cached)
        finally:
            result["wall_seconds"] = perf_counter() - start


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--max-tokens", type=positive, default=128)
    parser.add_argument("--label", default="")
    parser.add_argument("--prompt-file", type=Path, help="reuse or create the verified synthetic orbit prompt")
    parser.add_argument("--expect-cached", type=int, help="fail unless usage reports this cached token count")
    args = parser.parse_args()
    result = dict(status="error", label=args.label, model=args.model, case="orbit",
                  max_tokens=args.max_tokens, ttft_seconds=None, wall_seconds=None, usage=None)
    try:
        measure(args, result)
        result["status"] = "ok"
    except (ValueError, KeyError, TypeError, AttributeError, OSError, HTTPException, SystemExit) as error:
        result["error"] = str(error)
    print(json.dumps(result, separators=(",", ":")))
    return int(result["status"] != "ok")


if __name__ == "__main__":
    raise SystemExit(main())
