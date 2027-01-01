"""Exercise the probe against a local streaming HTTP endpoint."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from bench_ssd import origin, parse_event, positive, request_headers, verify_usage


HERE = Path(__file__).parent
PROBE = HERE / "bench_ssd.py"
PROMPT_HASH = "9f9987004b4a3ae8f7c6313ea1f6819e92df13b7e9397405a2d7b01b0a7ed314"


class Endpoint:
    def __init__(self, mode="ok"):
        self.mode = mode
        self.requests = []
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                size = int(self.headers["Content-Length"])
                endpoint.requests.append((self.path, json.loads(self.rfile.read(size))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()

                def event(data):
                    payload = data if data == "[DONE]" else json.dumps(data)
                    self.wfile.write(f"data: {payload}\n\n".encode())
                    self.wfile.flush()

                base = {"id": "test", "model": "model", "object": "chat.completion.chunk"}

                def chunk(delta, finish=None):
                    event({**base, "choices": [{"delta": delta, "finish_reason": finish}]})

                chunk({"role": "assistant"})
                chunk({"content": ""})
                if endpoint.mode == "ok":
                    time.sleep(0.1)
                if endpoint.mode != "no_content":
                    chunk({"content": "XQT84P9K\n"})
                    chunk({"content": "def validate(): pass"})
                chunk({}, "length")
                if endpoint.mode != "missing_usage":
                    cached = 0 if len(endpoint.requests) == 1 else 131072
                    details = {} if endpoint.mode == "missing_cached" else {"cached_tokens": cached}
                    prompt = 131071 if endpoint.mode == "wrong_prompt" else 131072
                    usage = {"prompt_tokens": prompt, "completion_tokens": 128,
                             "total_tokens": prompt + 128, "prompt_tokens_details": details,
                             "completion_tokens_details": {"reasoning_tokens": 0}}
                    event({**base, "choices": [], "usage": usage})
                    if endpoint.mode == "duplicate_usage":
                        event({**base, "choices": [], "usage": usage})
                event("[DONE]")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.01}, daemon=True)

    def __enter__(self):
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}"

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


def invoke(url, *args):
    return subprocess.run([sys.executable, str(PROBE), "--url", url, "--model", "model", *args],
                          cwd=HERE, capture_output=True, text=True, timeout=15)


class ProbeTests(unittest.TestCase):
    def test_cold_and_repeat_send_same_request_and_measure_content(self):
        endpoint = Endpoint()
        with tempfile.TemporaryDirectory() as directory, endpoint as url:
            saved = Path(directory) / "orbit.txt"
            start = time.perf_counter()
            cold = invoke(url, "--label", "cold", "--max-tokens", "128", "--prompt-file", str(saved))
            cold_elapsed = time.perf_counter() - start
            repeat = invoke(url, "--label", "repeat", "--max-tokens", "128", "--prompt-file", str(saved))
            self.assertEqual(cold.returncode, 0, cold.stderr + cold.stdout)
            self.assertEqual(repeat.returncode, 0, repeat.stderr + repeat.stdout)
            a, b = json.loads(cold.stdout), json.loads(repeat.stdout)
            self.assertEqual(a["status"], "ok")
            self.assertEqual(a["label"], "cold")
            self.assertEqual((a["prompt_tokens"], a["cached_tokens"]), (131072, 0))
            self.assertEqual((b["prompt_tokens"], b["cached_tokens"]), (131072, 131072))
            self.assertGreaterEqual(a["ttft_seconds"], 0.08)
            self.assertGreaterEqual(a["wall_seconds"], a["ttft_seconds"])
            self.assertLessEqual(a["wall_seconds"], cold_elapsed)
            self.assertTrue(a["orbit_match"])
            self.assertEqual(a["answer_excerpt"], "XQT84P9K\ndef validate(): pass")
            self.assertEqual(a["prompt_sha256"], PROMPT_HASH)
            self.assertEqual(hashlib.sha256(saved.read_bytes()).hexdigest(), PROMPT_HASH)
            self.assertEqual(a["body_sha256"], b["body_sha256"])
            self.assertEqual(endpoint.requests[0], endpoint.requests[1])
            path, body = endpoint.requests[0]
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(body["temperature"], 0)
            self.assertIs(body["stream"], True)
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(body["stream_options"], {"include_usage": True})
            self.assertEqual(body["max_tokens"], 128)

    def test_usage_must_establish_prompt_length_and_cached_tokens(self):
        for mode, detail in (("missing_usage", "usage"), ("wrong_prompt", "prompt"),
                             ("missing_cached", "cached")):
            with self.subTest(mode=mode):
                endpoint = Endpoint(mode)
                with endpoint as url:
                    result = invoke(url, "--label", mode)
                self.assertNotEqual(result.returncode, 0)
                data = json.loads(result.stdout)
                self.assertEqual(data["status"], "error")
                self.assertIn(detail, data["error"].lower())
                self.assertIsNotNone(data["ttft_seconds"])

    def test_usage_rejects_bad_completion_and_reasoning(self):
        usage = {"prompt_tokens": 131072, "completion_tokens": 128, "total_tokens": 131200,
                 "prompt_tokens_details": {"cached_tokens": 0},
                 "completion_tokens_details": {"reasoning_tokens": 0}}
        self.assertEqual(verify_usage(usage, 128, 0), (131072, 0, 128))
        self.assertEqual(verify_usage({**usage, "completion_tokens": 1, "total_tokens": 131073,
                                       "completion_tokens_details": {}}, 128, 0), (131072, 0, 1))
        for update, message in (({"completion_tokens": 0, "total_tokens": 131072}, "completion"),
                                ({"completion_tokens": True}, "completion"),
                                ({"completion_tokens": None}, "completion"),
                                ({"total_tokens": 1}, "total"),
                                ({"completion_tokens_details": "bad"}, "details"),
                                ({"completion_tokens_details": {"reasoning_tokens": 1}}, "reasoning")):
            with self.subTest(update=update), self.assertRaisesRegex(ValueError, message):
                verify_usage({**usage, **update}, 128, 0)

    def test_endpoint_and_sse_validation(self):
        for url in ("http://user:pass@example.org", "http://example.org/v1", "ftp://example.org",
                    "http://example.org/#fragment"):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "origin"):
                origin(url)
        with patch.dict(os.environ, {"OKTIN_SMOKE_BEARER": "example"}):
            self.assertEqual(request_headers()["Authorization"], "Bearer example")
        with patch.dict(os.environ, {"OKTIN_SMOKE_BEARER": "bad\nvalue"}):
            with self.assertRaisesRegex(ValueError, "bearer"):
                request_headers()
        base = {"model": "model", "choices": [{"delta": {"content": "ok"}}]}
        self.assertEqual(parse_event(base, "model", False), ("ok", None, False, None))
        for chunk, model, seen, message in (
            (base, "other", False, "model"), (base, "model", True, "usage"),
            ({"model": "model", "choices": [1, 2]}, "model", False, "choices"),
            ({"model": "model", "choices": [{"delta": {"reasoning_content": "x"}}]},
             "model", False, "reasoning"),
            ({"model": "model", "choices": [{"delta": {"content": 7}}]}, "model", False, "content"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                parse_event(chunk, model, seen)
        self.assertEqual(positive("1"), 1)
        with self.assertRaises(argparse.ArgumentTypeError):
            positive("0")

    def test_rejects_changed_saved_fixture_before_sending(self):
        endpoint = Endpoint()
        with tempfile.TemporaryDirectory() as directory, endpoint as url:
            saved = Path(directory) / "orbit.txt"
            saved.write_text("different prompt")
            result = invoke(url, "--prompt-file", str(saved))
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(json.loads(result.stdout)["status"], "error")
            self.assertEqual(endpoint.requests, [])

    def test_expect_cached_and_empty_stream_are_errors(self):
        for mode, args, detail in (("ok", ("--expect-cached", "131072"), "cached"),
                                   ("no_content", (), "content"),
                                   ("duplicate_usage", (), "usage")):
            with self.subTest(mode=mode):
                endpoint = Endpoint(mode)
                with endpoint as url:
                    result = invoke(url, *args)
                data = json.loads(result.stdout)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(data["status"], "error")
                self.assertIn(detail, data["error"].lower())


if __name__ == "__main__":
    unittest.main()
