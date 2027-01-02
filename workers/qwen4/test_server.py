"""Unix worker contract tests, runnable with Python's unittest without a GPU."""

import json
import queue
import select
import os
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch

if __package__:
    from . import server
else:
    import server


class Tokenizer:
    eos = {256}

    def encode(self, text):
        return list(text.encode())

    def decode(self, ids):
        if 257 in ids:
            raise KeyError(257)
        return bytes(ids).decode(errors="replace")

    def chat(self, messages, tools, enable_thinking, reasoning_effort, preserve_thinking):
        text = messages[-1]["content"]
        if text == "options":
            text = json.dumps([bool(tools), enable_thinking, reasoning_effort, preserve_thinking])
        return self.encode(text)

    def thinking(self, ids):
        return self.decode(ids).startswith("prefilled")

    def parse(self, ids, thinking):
        text = self.decode(ids)
        if thinking:
            text = "<think>" + text
        result = {}
        if text.startswith("<think>"):
            result["reasoning_content"], text = text[7:].split("</think>", 1)
        if "<tool_call>" in text:
            text, call = text.split("<tool_call>", 1)
            if not call.endswith("</tool_call>"):
                raise ValueError("truncated")
            result["tool_calls"] = [json.loads(call[:-12])]
        return dict(content=text, **result)


class Engine:
    def __init__(self, blocked, release):
        self.owner = threading.current_thread()
        self.blocked = blocked
        self.release = release

    def generate(self, prompt_ids, max_tokens, temperature, top_p, top_k, seed):
        assert threading.current_thread() is self.owner
        if prompt_ids == list(b"tenant"):
            prompt_ids = list(json.dumps(self.tenant).encode())
        stats = prompt_ids == list(b"stats")
        self.cached_tokens, self.draft_tokens, self.accepted_tokens = (3, 5, 2) if stats else (0, 0, 0)
        if prompt_ids == list(b"wait"):
            self.blocked.set()
            assert self.release.wait(5)
        if prompt_ids == list(b"params"):
            prompt_ids = list(json.dumps([max_tokens, temperature, top_p, top_k, seed]).encode())
        if prompt_ids == list(b"fail"):
            yield ord("x")
            raise RuntimeError("private engine error")
        yield from (prompt_ids + [256])[:max_tokens]


class Listener:
    """Pass connected Unix sockets directly to the production reader pool."""

    def __init__(self):
        self.incoming = queue.Queue()

    def accept(self):
        self.daemon = threading.current_thread().daemon
        conn = self.incoming.get()
        if conn is None:
            raise OSError("closed")
        return conn, None


def body(events):
    return json.loads("".join(e["text"] for e in events[:-1]))


def chat(text, **params):
    return {"messages": [{"role": "user", "content": text}], **params}


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.listener = Listener()
        cls.blocked, cls.release = threading.Event(), threading.Event()
        jobs = queue.Queue(maxsize=8)

        def run():
            engine = Engine(cls.blocked, cls.release)
            server._run(cls.listener, jobs, engine, Tokenizer(), "org/model", ["alias", "other"], 4096)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join, 5)
        cls.addClassCleanup(jobs.put, None)
        for _ in range(4):
            cls.addClassCleanup(cls.listener.incoming.put, None)

    def send(self, method="infer.stream", data=None, **params):
        if data is not None:
            params["prompt"] = json.dumps(data)
        conn, peer = socket.socketpair()
        self.addCleanup(conn.close)
        conn.settimeout(3)
        self.listener.incoming.put(peer)
        request = {"id": "test", "method": method, "params": params}
        conn.sendall(json.dumps(request).encode() + b"\n")
        return conn

    def receive(self, conn, status=200):
        with conn.makefile("rb") as stream:
            events = [json.loads(line) for line in stream]
        self.assertTrue(all(e["id"] == "test" for e in events))
        self.assertEqual(events[-1]["event"], "worker.done")
        self.assertEqual(events[-1]["status"], status, events[:2])
        return events

    def call(self, *args, status=200, **kwargs):
        return self.receive(self.send(*args, **kwargs), status)

    def chunks(self, **params):
        events = self.call(data=dict(params, stream=True))
        self.assertTrue(all(e["event"] == "worker.sse" for e in events[:-1]))
        self.assertEqual(events[-2]["text"], "data: [DONE]\n\n")
        return [json.loads(e["text"].removeprefix("data: ")) for e in events[:-2]]

    def test_bind_private_socket(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runtime" / "q.sock"
            with patch.dict(os.environ, {"OKTIN_WORKER_SOCKET": str(path)}):
                with patch.object(server, "_run") as run:
                    def check(listener, *args):
                        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                        self.assertEqual(path.parent.stat().st_mode & 0o777, 0o700)
                        with socket.socket(socket.AF_UNIX) as conn:
                            conn.connect(str(path))
                            listener.accept()[0].close()
                    run.side_effect = check
                    try:
                        server.serve(None, None, "test", [], 4096)
                    except PermissionError as exc:
                        if exc.errno == 1:
                            self.skipTest("Unix bind forbidden in this sandbox")
                        raise
                    run.assert_called_once()
                    self.assertFalse(path.exists())

    def test_listener_cleanup_after_engine_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "runtime" / "q.sock"
            with patch.dict(os.environ, {"OKTIN_WORKER_SOCKET": str(path)}), \
                    patch.object(server.socket, "socket") as sock, \
                    patch.object(server, "_run", side_effect=RuntimeError("engine failed")) as run:
                listener = sock.return_value.__enter__.return_value
                listener.bind.side_effect = lambda name: Path(name).touch()
                with self.assertRaisesRegex(RuntimeError, "engine failed"):
                    server.serve(None, None, "test", [], 4096)
                listener.listen.assert_called_once()
                self.assertFalse(path.exists())
                run.side_effect = lambda *args: path.unlink()
                server.serve(None, None, "test", [], 4096)

    def test_insecure_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp).chmod(0o755)
            with patch.dict(os.environ, {"OKTIN_WORKER_SOCKET": str(Path(tmp) / "q.sock")}):
                with self.assertRaisesRegex(PermissionError, "private directory"):
                    server.serve(None, None, "test", [], 4096)
                Path(tmp).chmod(0o700)
                with patch.object(server.os, "geteuid", return_value=os.geteuid() + 1):
                    with self.assertRaisesRegex(PermissionError, "private directory"):
                        server.serve(None, None, "test", [], 4096)

    def test_metadata_and_tokenization(self):
        events = self.call("models.list")
        self.assertTrue(self.listener.daemon, "idle IPC readers must not block worker shutdown")
        models = body(events)["data"]
        self.assertEqual(events[-1], {"id":"test", "event":"worker.done", "status":200,
                                     "prompt_tokens":0, "output_tokens":0, "cached_tokens":0})
        self.assertEqual(models[0]["created"], 0)
        self.assertEqual([m["id"] for m in models], ["org/model", "alias", "other"])
        self.assertEqual({m["root"] for m in models}, {"org/model"})
        self.assertEqual(body(self.call("models.list", model="alias")), models[1])
        self.call("models.list", model="missing", status=404)
        self.call("unknown", status=404)
        for data in [{"prompt": "й"}, chat("й", model="alias")]:
            result = body(self.call("tokenize", data))
            self.assertEqual(result["tokens"], list("й".encode()))
            self.assertEqual(result["count"], 2)
            self.assertEqual(result["max_model_len"], 4096)
            self.assertEqual(body(self.call("detokenize", {"tokens": result["tokens"]}))["prompt"], "й")

    def test_non_streaming_uses_requested_model_usage_and_sampling(self):
        events = self.call(data=chat("params", model="other", max_completion_tokens=72,
                                      temperature=0, top_p=.8, top_k=10, seed=7))
        result = body(events)
        self.assertEqual(result["model"], "other")
        self.assertEqual(result["object"], "chat.completion")
        choice = result["choices"][0]
        self.assertEqual(choice["index"], 0)
        self.assertEqual(choice["finish_reason"], "stop")
        message = choice["message"]
        self.assertEqual(message["role"], "assistant")
        self.assertEqual(json.loads(message["content"]), [72, 0, .8, 10, 7])
        self.assertEqual(events[-1]["prompt_tokens"], 6)
        self.assertEqual(events[-1]["output_tokens"], len(message["content"]) + 1)
        self.assertEqual(result["usage"]["completion_tokens"], events[-1]["output_tokens"])
        self.assertEqual(result["usage"]["total_tokens"], events[-1]["output_tokens"] + 6)
        self.assertEqual(result["usage"]["completion_tokens_details"]["reasoning_tokens"], 0)

    def test_tenant_is_scoped_to_the_ipc_request(self):
        data = chat("tenant", system="untrusted", tenant="forged")
        for ipc, expected in (({"system": "team-a"}, "team-a"), ({}, None),
                              ({"system": "team-b"}, "team-b"), ({"system": ""}, None),
                              ({"system": 42}, None)):
            reply = body(self.call(data=data, **ipc))
            self.assertEqual(json.loads(reply["choices"][0]["message"]["content"]), expected)

    def test_cache_and_draft_usage_in_json_and_sse(self):
        for stream in (False, True):
            events = self.call(data=chat("stats", stream=stream, stream_options={"include_usage": True}))
            result = json.loads(events[-3]["text"].removeprefix("data: ")) if stream else body(events)
            usage = result["usage"]
            self.assertEqual(usage["prompt_tokens"], 5)
            self.assertEqual(events[-1]["prompt_tokens"], 5)
            self.assertEqual(events[-1]["cached_tokens"], 3)
            self.assertEqual(usage["prompt_tokens_details"], {"cached_tokens": 3})
            self.assertEqual(usage["completion_tokens_details"],
                             {"reasoning_tokens": 0, "accepted_prediction_tokens": 2,
                              "rejected_prediction_tokens": 3})
        events = self.call(data=chat("cold"))
        usage = body(events)["usage"]
        self.assertEqual(events[-1]["cached_tokens"], 0)
        self.assertEqual(usage["prompt_tokens_details"], {"cached_tokens": 0})
        self.assertEqual(usage["completion_tokens_details"], {"reasoning_tokens": 0})

    def test_tool_calls_and_thinking(self):
        tool = {"type": "function", "function": {"name": "lookup"}}
        params = dict(tools=[tool], reasoning_effort="high",
                      chat_template_kwargs={"enable_thinking": True, "preserve_thinking": False})
        options = body(self.call(data=chat("options", **params)))["choices"][0]["message"]
        self.assertEqual(json.loads(options["content"]), [True, True, "high", False])
        prompt = 'prefilled</think>🙂<tool_call>{"name":"lookup","arguments":{"q":"猫"}}</tool_call>'
        request = chat(prompt, **params)
        choice = body(self.call(data=request))["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["reasoning_content"], "prefilled")
        self.assertEqual(choice["message"]["content"], "🙂")
        chunks = self.chunks(**request)
        deltas = [c["choices"][0]["delta"] for c in chunks]
        self.assertEqual("".join(d.get("content", "") for d in deltas), "🙂")
        self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "prefilled")
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")
        call = next(d["tool_calls"][0] for d in deltas if "tool_calls" in d)
        self.assertEqual(call["index"], 0)
        self.assertEqual(call["function"]["name"], "lookup")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"q": "猫"})

    def test_stream_chunks_split_utf8_and_think_tags(self):
        chunks = self.chunks(**chat("<think>думаю</think>3 < 4 🙂",
                                    stream_options={"include_usage": True}))
        usage = chunks.pop()
        self.assertEqual(usage["choices"], [])
        self.assertGreater(usage["usage"]["completion_tokens_details"]["reasoning_tokens"], 0)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len({c["id"] for c in chunks}), 1)
        self.assertTrue(all(c["choices"][0]["index"] == 0 for c in chunks))
        deltas = [c["choices"][0]["delta"] for c in chunks]
        self.assertEqual(deltas[0]["role"], "assistant")
        self.assertEqual("".join(d.get("content", "") for d in deltas), "3 < 4 🙂")
        self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "думаю")

    def test_length_limit_omits_incomplete_tool(self):
        data = chat("ok<tool_call>private", max_tokens=16)
        choice = body(self.call(data=data))["choices"][0]
        self.assertEqual(choice["finish_reason"], "length")
        self.assertEqual(choice["message"]["content"], "ok")
        chunks = self.chunks(**data)
        self.assertNotIn("private", str(chunks))
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")

    def test_invalid_requests_do_not_start_streaming(self):
        self.call(data=chat("ok", model="x"), status=404)
        self.call(data=chat("a" * 4097), status=400)
        for fields in ({"max_tokens": 0}, {"max_tokens": 4096}, {"seed": True}, {"messages": []},
                       {"temperature": -1}, {"top_p": 1.1}, {"top_k": 1.2}, {"n": 2},
                       {"tools": [1]}, {"logprobs": True}, {"stream_options": "x"},
                       {"messages": [{"role":"user", "content":[{"type":"image_url"}]}]}):
            events = self.call(data=chat("x", stream=True, **fields), status=400)
            self.assertEqual(events[0]["event"], "delta")
            self.assertIn("error", body(events))
        self.call("infer.stream", prompt="{", status=400)
        self.call("tokenize", {"prompt": 5}, status=400)
        self.call("detokenize", {"tokens": [True]}, status=400)
        self.call("detokenize", {"tokens": [257]}, status=400)
        invalid = self.call("detokenize", {"tokens": [2**31]}, status=400)
        self.assertIn("token id", body(invalid)["error"]["message"])
        self.call("detokenize", {"tokens": [0] * 4097}, status=400)
        self.call("detokenize", {"tokens": [0] * 4096})
        self.call("tokenize", {"prompt": "x" * 4096})
        self.call("tokenize", {"prompt": "x" * 4097}, status=400)

    def test_text_parts_and_tool_history(self):
        parts = [{"type": "text", "text": t} for t in ("a", "b")]
        data = chat(parts)
        data["messages"].insert(0, {"role": "assistant", "content": None,
                                    "tool_calls": [{"type":"function", "function":{"name":"f","arguments":"{}"}}]})
        self.assertEqual(body(self.call("tokenize", data))["tokens"], [97, 98])
        for message in [{"role": "assistant", "content": None},
                        {"role": "user", "content": None, "tool_calls": [1]},
                        {"role": "user", "content": [{"type": "image", "text": "a"}]},
                        {"role": "user", "content": [{"type": "text", "text": 1}]},
                        {"role": "other", "content": "x"}]:
            self.call(data={"messages": [message]}, status=400)
        for tool in [{"type":"custom","function":{"name":"x"}},
                     {"type":"function","function":{"name":1}},
                     {"type":"function","function":{"name":""}}]:
            self.call(data=chat("x", tools=[tool]), status=400)
        self.call(data=chat("x", tool_choice="required"), status=400)
        self.call(data=chat("x", reasoning_effort=1), status=400)
        self.call(data=chat("x", enable_thinking="true"), status=400)
        options = body(self.call(data=chat("options")))["choices"][0]["message"]
        self.assertEqual(json.loads(options["content"]), [False, None, None, True])

    def test_sampler_bounds(self):
        self.assertEqual(server._sampling({}, 12), (12, 1, .95, 20, None))
        self.assertEqual(server._sampling({"temperature":2, "top_p":1, "top_k":-1, "seed":-2**63}, 9),
                         (9, 2, 1, -1, -2**63))
        for bad in [{"n":0}, {"temperature":True}, {"top_p":0}, {"top_k":2**31},
                    {"seed":2**63}, {"seed":-2**63-1}, {"top_k":-2}]:
            with self.assertRaises(ValueError):
                server._sampling(bad, 5)

    def test_frame_limits_and_unicode(self):
        self.assertIn("🙂", server._json("🙂"))
        with self.assertRaises(ValueError):
            server._json(float("nan"))
        with patch.object(server, "CHUNK_LIMIT", 16):
            raw = '{"x":"🙂"}'
            request = {"prompt":raw.ljust(32 - 3)}
            self.assertEqual(server._body("tokenize", request), {"x":"🙂"})
            self.assertEqual(server._body("infer.stream", {"prompt":raw + " " * 25}), {"x":"🙂"})
            with self.assertRaises(ValueError):
                server._body("tokenize", {"prompt":raw + " " * 25})
        client, peer = socket.socketpair()
        with client, peer, patch.object(server, "FRAME_LIMIT", 6), patch.object(server, "CHUNK_LIMIT", 14):
            reply = server.Reply(peer)
            reply.finish("🙂")
            with self.assertRaises(ValueError):
                reply.finish("🙂x")
            reply.sse("🙂")
            with self.assertRaises(ValueError):
                reply.sse("🙂x")

    def test_ipc_id_and_line_rules(self):
        for req_id, ending, valid in (("猫" * 42 + "ab", b"\n", True), ("a" * 129, b"\n", False),
                                      ("abc", b"", False), (42, b"\n", False)):
            client, peer = socket.socketpair()
            with client, peer:
                client.sendall(json.dumps({"id": req_id, "method":"ping"}).encode() + ending)
                client.shutdown(socket.SHUT_WR)
                if valid:
                    self.assertEqual(server._request(server.Reply(peer)), ("ping", {}))
                else:
                    with self.assertRaises(ValueError):
                        server._request(server.Reply(peer))

    def test_incremental_decode_does_not_buffer_the_response(self):
        text = iter(server._fragments(b"hello", Tokenizer(), False))
        self.assertEqual(next(text), ("content", "h"))
        self.assertEqual(list(server._fragments(b"\xfe" * 8, Tokenizer(), False)), [("content", "�" * 8)])
        self.assertEqual(list(server._fragments("🙂".encode()[:3], Tokenizer(), False)), [])
        self.assertEqual(list(server._fragments(b"1 <", Tokenizer(), False)),
                         [("content", "1"), ("content", " "), ("content", "<")])

    def test_disconnect_and_error_do_not_kill_worker(self):
        self.send(data=chat("gone", stream=True)).close()
        self.send(data=chat("gone", temperature=-1)).close()
        failure = self.call(data=chat("fail"), status=500)
        self.assertEqual(body(failure)["error"]["type"], "server_error")
        self.assertNotIn("private engine error", str(failure))
        self.assertIn("error", self.chunks(**chat("fail"))[-1])
        self.assertEqual(body(self.call(data=chat("ok")))["choices"][0]["message"]["content"], "ok")

    def test_ping_during_decode_and_bounded_queue(self):
        first = self.send(data=chat("wait"))
        try:
            self.assertTrue(self.blocked.wait(2))
            pending = [self.send(data=chat("ok")) for _ in range(9)]
            busy, _, _ = select.select(pending, [], [], 2)
            self.assertEqual(len(busy), 1)
            self.receive(busy[0], status=429)
            pending.remove(busy[0])
            self.call("ping")
        finally:
            self.release.set()
        for conn in [first, *pending]:
            self.receive(conn)


if __name__ == "__main__":
    unittest.main()
