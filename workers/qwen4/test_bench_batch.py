"""Local integration tests for the standalone streaming benchmark."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import statistics
import sys
import tempfile
import threading
import time
import unittest

BENCH = Path(__file__).with_name("bench_batch.py")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_POST(self):
        if self.headers.get("Authorization"):
            self.send_error(403, "unexpected authorization")
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with self.server.lock:
            self.server.requests.append((self.path, body))
        mode = body["model"]
        if mode == "http-error":
            data = b'{"error":{"message":"capacity unavailable"}}'
            self.send_response(503)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if mode == "gated":
            try:
                self.server.gate.wait(timeout=2)
            except threading.BrokenBarrierError:
                self.send_error(503, "requests did not overlap")
                return
        self.send_response(200)
        self.send_header("Content-Type", "application/json" if mode == "non-sse" else "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        if mode == "non-sse":
            self.wfile.write(b"{}")
            return

        def event(obj):
            data = json.dumps(obj, separators=(",", ":"))
            self.wfile.write(("data: " + data + "\n\n").encode())
            self.wfile.flush()

        if mode == "comment":
            self.wfile.write(b": keepalive\n\nevent: update\n\n")
        event({"choices": [{"delta": {"role": "assistant"}}]})
        time.sleep(0.04)
        if mode == "over-line":
            try:
                self.wfile.write(b"data: " + b"x" * (1024 * 1024 + 1) + b"\n\n")
                self.wfile.flush()
            except BrokenPipeError:
                pass
            return
        if mode == "bad-object":
            event([])
            return
        if mode == "corrupt":
            self.wfile.write(b"data: {broken json}\n\n")
            self.wfile.flush()
            return
        if mode == "reasoning":
            event({"choices": [{"delta": {"reasoning_content": "hidden reasoning"}}]})
        if mode == "sse-error":
            event({"error": {"message": "generation failed — превышение"}})
            return
        if mode == "reasoning-tag":
            event({"choices": [{"delta": {"content": "<thi"}}]})
            event({"choices": [{"delta": {"content": "nk>hidden"}}]})
        elif mode == "non-text":
            event({"choices": [{"delta": {"content": ["not a string"]}}]})
        elif mode != "no-content":
            event({"choices": [{"delta": {"content": "he"}}]})
            event({"choices": [{"delta": {"content": "llo world"}}]})
        if mode == "truncated":
            return
        event({"choices": [{"delta": {}, "finish_reason": "length"}]})
        if mode != "missing-usage":
            count = body["max_tokens"] + (1 if mode == "over" else -1 if mode == "short" else 0)
            details = (
                ""
                if mode == "no-details"
                else (
                    ',"prompt_tokens_details":{"cached_tokens":2},'
                    '"completion_tokens_details":{"reasoning_tokens":0}'
                )
            )
            # Split the JSON across SSE data lines; the client must join them.
            self.wfile.write(
                (
                    'data: {"choices":[],\n'
                    f'data: "usage":{{"prompt_tokens":13,"completion_tokens":{count}{details}}}}}\n\n'
                ).encode()
            )
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class StreamHarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.server.lock = threading.Lock()
        cls.server.requests = []
        cls.server.gate = threading.Barrier(2)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def run_bench(self, model="good", *args):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.json"
            cmd = [
                sys.executable,
                "-B",
                str(BENCH),
                "--url",
                self.base + "/v1",
                "--model",
                model,
                "--output",
                str(output),
                "--rounds",
                "2",
                "--tokens",
                "7",
                "--levels",
                "1,2",
                "--warmup",
                "1",
                "--seed",
                "comparison-seed",
                "--sample-chars",
                "5",
                *args,
            ]
            env = dict(os.environ, OPENAI_API_KEY="unused", HTTP_PROXY="http://127.0.0.1:9", NO_PROXY="")
            proc = subprocess.run(cmd, text=True, capture_output=True, timeout=20, env=env)
            self.assertTrue(output.exists(), f"missing report, exit={proc.returncode}, stderr={proc.stderr}")
            return proc, json.loads(output.read_text())

    def test_usage_ttft_throughput_samples_and_reproducibility(self):
        with self.server.lock:
            self.server.requests.clear()
        proc, report = self.run_bench()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(report["warmups"]), 1)
        self.assertEqual(len(report["waves"]), 4)
        self.assertEqual([x["concurrency"] for x in report["waves"]], [1, 2, 1, 2])
        self.assertEqual([x["valid_rounds"] for x in report["summary"]], [2, 2])
        self.assertEqual(report["global"]["error_count"], 0)
        for summary in report["summary"]:
            matching = [w for w in report["waves"] if w["concurrency"] == summary["concurrency"]]
            self.assertAlmostEqual(
                summary["median_output_tps"], statistics.median(w["output_tps"] for w in matching)
            )
            self.assertAlmostEqual(
                summary["median_ttft_s"],
                statistics.median(statistics.median(r["ttft_s"] for r in w["requests"]) for w in matching),
            )
        for wave in report["waves"]:
            self.assertTrue(wave["comparable"])
            self.assertLess(wave["wall_s"], 3)
            self.assertEqual(wave["output_tokens"], 7 * wave["concurrency"])
            self.assertAlmostEqual(wave["output_tps"], wave["output_tokens"] / wave["wall_s"])
            for req in wave["requests"]:
                self.assertEqual(req["completion_tokens"], 7)
                self.assertEqual(req["prompt_tokens"], 13)
                self.assertEqual(req["cached_tokens"], 2)
                self.assertGreaterEqual(req["ttft_s"], 0.035)  # role-only delta must not start TTFT
                self.assertGreaterEqual(req["elapsed_s"], req["ttft_s"])
                self.assertLessEqual(req["elapsed_s"], wave["wall_s"])
                self.assertLess(req["start_offset_s"], wave["wall_s"])
                self.assertEqual(req["sample"], "hello")
                self.assertEqual(req["finish_reason"], "length")
                self.assertIsNone(req["error"])
        with self.server.lock:
            first = list(self.server.requests)
            self.server.requests.clear()
        self.assertEqual(len(first), 7)
        self.assertTrue(all(path == "/v1/chat/completions" for path, _ in first))
        bodies = [b for _, b in first]
        for body in bodies:
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["top_p"], 1)
            self.assertEqual(body["max_tokens"], 7)
            self.assertTrue(body["stream"])
            self.assertTrue(body["stream_options"]["include_usage"])
            self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
        prompts = [b["messages"][0]["content"] for b in bodies]
        self.assertEqual(len(prompts), len(set(prompts)))
        self.assertTrue(all("1000" in p and "numbered" in p.lower() for p in prompts))
        proc2, report2 = self.run_bench("good-2")
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        # Arrival order can differ within a concurrent wave.
        first_hashes = sorted(req["prompt_sha256"] for wave in report["waves"] for req in wave["requests"])
        second_hashes = sorted(req["prompt_sha256"] for wave in report2["waves"] for req in wave["requests"])
        self.assertEqual(first_hashes, second_hashes)
        self.assertEqual(len(first_hashes), len(set(first_hashes)))

    def test_long_prompt_keeps_unique_request_first(self):
        proc, report = self.run_bench("good", "--levels", "1", "--rounds", "1",
                                      "--warmup", "0", "--prompt-repeats", "48")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        with self.server.lock:
            prompt = self.server.requests[-1][1]["messages"][0]["content"]
        self.assertTrue(prompt.startswith("Request "))
        self.assertEqual(prompt.count("A quiet forest. "), 48)
        self.assertEqual(report["config"]["prompt_repeats"], 48)

    def test_requests_overlap_in_a_wave(self):
        proc, report = self.run_bench("gated", "--rounds", "1", "--levels", "2", "--warmup", "0")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(report["waves"][0]["comparable"])
        self.assertEqual(report["waves"][0]["concurrency"], 2)

    def test_errors_are_explicit_and_never_used_for_medians(self):
        for model, text in [
            ("http-error", "503"),
            ("sse-error", "generation failed"),
            ("missing-usage", "usage"),
            ("truncated", "DONE"),
            ("corrupt", "JSON"),
            ("reasoning", "reasoning"),
            ("over", "budget"),
            ("reasoning-tag", "reasoning"),
            ("bad-object", "JSON"),
            ("over-line", "exceeds"),
            ("no-content", "no generated text"),
            ("non-text", "not text"),
            ("non-sse", "event-stream"),
        ]:
            with self.subTest(model=model):
                proc, report = self.run_bench(model, "--rounds", "1", "--levels", "1", "--warmup", "0")
                self.assertNotEqual(proc.returncode, 0)
                wave = report["waves"][0]
                self.assertFalse(wave["comparable"])
                self.assertIn(text.lower(), wave["requests"][0]["error"].lower())
                if model == "sse-error":
                    self.assertIn("превышение", wave["requests"][0]["error"])
                self.assertEqual(report["summary"][0]["valid_rounds"], 0)
                self.assertIsNone(report["summary"][0]["median_output_tps"])
                self.assertEqual(report["global"]["error_count"], 1)

    def test_sse_comments_and_empty_frames_are_ignored(self):
        proc, report = self.run_bench("comment", "--rounds", "1", "--levels", "1", "--warmup", "0")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(report["waves"][0]["comparable"])

    def test_invalid_url_is_reported_for_the_entire_wave(self):
        proc, report = self.run_bench(
            "good", "--url", "not-a-url", "--rounds", "1", "--levels", "2", "--warmup", "0"
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(report["global"]["error_count"], 2)
        self.assertTrue(all(req["error"] for req in report["waves"][0]["requests"]))

    def test_optional_details_and_zero_length_sample(self):
        proc, report = self.run_bench(
            "no-details", "--rounds", "1", "--levels", "1", "--warmup", "0", "--sample-chars", "0"
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        req = report["waves"][0]["requests"][0]
        self.assertEqual(req["sample"], "")
        self.assertIsNone(req["cached_tokens"])
        self.assertIsNone(req["reasoning_tokens"])

    def test_invalid_cli_settings_are_rejected(self):
        for args in [
            ("--rounds", "0"),
            ("--levels", "2,2"),
            ("--levels", "257"),
            ("--levels", "bad"),
            ("--warmup", "-1"),
            ("--prompt-repeats", "-1"),
            ("--sample-chars", "-1"),
        ]:
            with self.subTest(args=args):
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(BENCH),
                        "--url",
                        self.base,
                        "--model",
                        "good",
                        "--output",
                        "unused.json",
                        *args,
                    ],
                    text=True,
                    capture_output=True,
                    timeout=5,
                )
                self.assertEqual(proc.returncode, 2, proc.stderr)

    def test_short_output_is_reported_but_excluded_from_comparison(self):
        proc, report = self.run_bench("short", "--rounds", "1", "--levels", "1", "--warmup", "0")
        self.assertNotEqual(proc.returncode, 0)
        wave = report["waves"][0]
        self.assertFalse(wave["comparable"])
        self.assertEqual(wave["short_requests"], 1)
        self.assertEqual(wave["output_tokens"], 6)
        self.assertGreater(wave["output_tps"], 0)
        self.assertEqual(report["summary"][0]["valid_rounds"], 0)


if __name__ == "__main__":
    unittest.main()
