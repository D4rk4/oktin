#!/usr/bin/env python3
"""Streaming benchmark. Run with the SAME fresh seed for both engines:
  python3 bench_batch.py --url http://127.0.0.1:8000/v1 --model MODEL --output run.json \
    --seed experiment-01 --rounds 3 --tokens 128 --levels 1,2,4,8,16

--url accepts a server root, a /v1 base, or a full chat completions URL.
Use a new seed per paired experiment so earlier prompts cannot be cached.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def levels_arg(value):
    try:
        nums = [positive(x) for x in value.split(",")]
    except (ValueError, argparse.ArgumentTypeError):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    if len(set(nums)) != len(nums) or max(nums) > 256:
        raise argparse.ArgumentTypeError("levels must be unique and at most 256")
    return nums


def endpoint(url):
    url = url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    return url + ("/chat/completions" if url.endswith("/v1") else "/v1/chat/completions")


def prompt_for(seed, phase, round_index, level, index, repeats=0):
    # Put the unique nonce first to prevent reuse of a shared long prompt prefix.
    seed_hash = hashlib.sha256(seed.encode()).hexdigest()[:16]
    nonce = f"{seed_hash}-{phase}-{round_index}-{level}-{index}"
    padding = "A quiet forest. " * repeats
    prompt = (
        f"Request {nonce}. {padding}Write 1000 numbered descriptive lines about a fictional "
        "landscape, each with a distinct visual detail. Start at line 1; "
        "continue without reasoning, introduction, or commentary."
    )
    return nonce, prompt


def sse_events(response):
    parts, size = [], 0
    while True:
        raw = response.readline(1024 * 1024 + 1)
        if not raw:
            return
        if len(raw) > 1024 * 1024:
            raise ValueError("SSE line exceeds 1 MiB")
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if parts:
                yield "\n".join(parts)
                parts, size = [], 0
        elif line.startswith("data:"):
            part = line[5:].removeprefix(" ")
            size += len(part)
            if size > 4 * 1024 * 1024:
                raise ValueError("SSE event exceeds 4 MiB")
            parts.append(part)


def request_one(args, phase, round_index, level, index, barrier):
    nonce, prompt = prompt_for(args.seed, phase, round_index, level, index, args.prompt_repeats)
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
        "top_p": 1,
        "max_tokens": args.tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    body = json.dumps(payload).encode()
    open_url = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
    result = {
        "index": index,
        "nonce": nonce,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "http_status": None,
        "ttft_s": None,
        "elapsed_s": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "cached_tokens": None,
        "reasoning_tokens": None,
        "finish_reason": None,
        "sample": "",
        "text_chars": 0,
        "error": None,
    }
    barrier.wait()
    start = time.perf_counter()
    done, usage, reasoning, tail = False, None, False, ""
    try:
        req = urllib.request.Request(
            endpoint(args.url),
            body,
            {"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        with open_url(req, timeout=args.timeout) as response:
            result["http_status"] = response.status
            if response.headers.get("Content-Type", "").split(";")[0].strip().lower() != "text/event-stream":
                raise ValueError("expected text/event-stream response")
            for data in sse_events(response):
                if data == "[DONE]":
                    done = True
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON in SSE event: {exc.msg}") from exc
                if not isinstance(obj, dict):
                    raise ValueError("invalid JSON SSE object")
                if obj.get("error"):
                    raise ValueError("server error: " + json.dumps(obj["error"], ensure_ascii=False)[:512])
                if obj.get("usage") is not None:
                    usage = obj["usage"]
                for choice in obj.get("choices") or []:
                    if choice.get("finish_reason") is not None:
                        result["finish_reason"] = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    reasoning |= bool(delta.get("reasoning_content") or delta.get("reasoning"))
                    text = delta.get("content")
                    if text is not None and not isinstance(text, str):
                        raise ValueError("streamed content is not text")
                    if text:
                        if result["ttft_s"] is None:
                            result["ttft_s"] = time.perf_counter() - start
                        result["text_chars"] += len(text)
                        result["sample"] += text[: max(0, args.sample_chars - len(result["sample"]))]
                        reasoning |= "<think>" in tail + text
                        tail = (tail + text)[-16:]
        if not done:
            raise ValueError("stream ended without [DONE]")
        if not isinstance(usage, dict) or type(usage.get("completion_tokens")) is not int:
            raise ValueError("missing or invalid completion usage")
        if not 0 <= usage["completion_tokens"] <= args.tokens:
            raise ValueError("completion usage outside requested budget")
        result["completion_tokens"] = usage["completion_tokens"]
        result["prompt_tokens"] = usage.get("prompt_tokens")
        result["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get(
            "cached_tokens", usage.get("cached_tokens")
        )
        result["reasoning_tokens"] = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if reasoning or result["reasoning_tokens"]:
            raise ValueError("server emitted reasoning")
        if result["ttft_s"] is None:
            raise ValueError("stream contained no generated text")
    except urllib.error.HTTPError as exc:
        result["http_status"] = exc.code
        result["error"] = f"HTTP {exc.code}: " + exc.read(512).decode("utf-8", "replace")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    end = time.perf_counter()
    result["elapsed_s"] = end - start
    result["_start"], result["_end"] = start, end
    return result


def run_wave(args, phase, round_index, level):
    barrier = threading.Barrier(level)
    with ThreadPoolExecutor(max_workers=level) as pool:
        futures = [
            pool.submit(request_one, args, phase, round_index, level, i, barrier) for i in range(level)
        ]
        requests = [future.result() for future in futures]
    first = min(x["_start"] for x in requests)
    wall = max(x["_end"] for x in requests) - first
    for item in requests:
        item["start_offset_s"] = item.pop("_start") - first
        item.pop("_end")
    errors = sum(x["error"] is not None for x in requests)
    complete = all(x["completion_tokens"] is not None for x in requests)
    output = sum(x["completion_tokens"] for x in requests) if complete else None
    short = sum(x["completion_tokens"] is not None and x["completion_tokens"] < args.tokens for x in requests)
    return {
        "phase": phase,
        "round": round_index,
        "concurrency": level,
        "wall_s": wall,
        "output_tokens": output,
        "output_tps": output / wall if output is not None and wall > 0 else None,
        "error_count": errors,
        "short_requests": short,
        "comparable": errors == 0 and short == 0 and complete,
        "requests": requests,
    }


def summarize(waves, levels):
    result = []
    for level in levels:
        selected = [w for w in waves if w["concurrency"] == level]
        valid = [w for w in selected if w["comparable"]]
        median = lambda values: statistics.median(values) if values else None
        result.append(
            {
                "concurrency": level,
                "rounds": len(selected),
                "valid_rounds": len(valid),
                "median_output_tps": median([w["output_tps"] for w in valid]),
                "median_wall_s": median([w["wall_s"] for w in valid]),
                "median_ttft_s": median(
                    [statistics.median(r["ttft_s"] for r in w["requests"]) for w in valid]
                ),
                "median_elapsed_s": median(
                    [statistics.median(r["elapsed_s"] for r in w["requests"]) for w in valid]
                ),
            }
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for option in ("url", "model", "output"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--rounds", type=positive, default=3)
    parser.add_argument("--tokens", type=positive, default=128, help="output budget per session")
    parser.add_argument("--levels", type=levels_arg, default=levels_arg("1,2,4,8,16"))
    parser.add_argument("--seed", default="oktin-pr145-batch-v1", help="same fresh value for both engines")
    parser.add_argument("--warmup", type=int, default=1, help="number of single-request warmup waves")
    parser.add_argument("--timeout", type=positive, default=300, help="socket timeout in seconds")
    parser.add_argument("--sample-chars", type=int, default=240, help="saved output characters per request")
    parser.add_argument("--prompt-repeats", type=int, default=0,
                        help="repeat a filler sentence after each unique request ID to exercise long prefill")
    args = parser.parse_args(argv)
    if args.prompt_repeats < 0:
        parser.error("--prompt-repeats must be nonnegative")
    if args.warmup < 0 or args.sample_chars < 0:
        parser.error("--warmup and --sample-chars must be nonnegative")
    started = datetime.now(timezone.utc).isoformat()
    warmups = [run_wave(args, "warmup", i, 1) for i in range(args.warmup)]
    waves = []
    for i in range(args.rounds):
        for level in args.levels:
            wave = run_wave(args, "measured", i, level)
            waves.append(wave)
            print(
                f"round={i + 1} concurrency={level} wall={wave['wall_s']:.3f}s "
                f"output_tps={wave['output_tps']} errors={wave['error_count']} "
                f"short={wave['short_requests']}",
                file=sys.stderr,
                flush=True,
            )
    report = {
        "schema_version": 1,
        "started_at_utc": started,
        "config": dict(vars(args), url=endpoint(args.url), temperature=0, thinking=False),
        "warmups": warmups,
        "waves": waves,
        "summary": summarize(waves, args.levels),
        "global": {
            "wave_count": len(waves),
            "valid_waves": sum(w["comparable"] for w in waves),
            "request_count": sum(w["concurrency"] for w in waves),
            "error_count": sum(w["error_count"] for w in waves),
            "short_requests": sum(w["short_requests"] for w in waves),
        },
    }
    Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return int(any(not wave["comparable"] for wave in warmups + waves))


if __name__ == "__main__":
    sys.exit(main())
