"""CPU-only private IPC and scheduling tests for the batched Qwen4 adapter."""
import io
import json
import os
from pathlib import Path
import queue
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

if __package__:
    from . import batch_server, server
    from .test_server import Listener, Tokenizer, body, chat
else:
    import batch_server
    import server
    from test_server import Listener, Tokenizer, body, chat


class FakeCodec(Tokenizer):
    def decode(self, ids):
        if ids and all(token == 257 for token in ids):
            return "x" * (8192 * len(ids))
        return super().decode(ids)


class FakeBatch:
    def __init__(self):
        self.owner = None
        self.active = {}
        self.calls = []
        self.released = []
        self.blocked = threading.Event()
        self.resume = threading.Event()
        self.released_event = threading.Event()

    def prefill(self, prompts, slots):
        assert threading.current_thread() is self.owner
        self.calls.append(("prefill", list(slots), [len(p) for p in prompts]))
        outputs = []
        for prompt, slot in zip(prompts, slots):
            name = bytes(prompt).decode()
            if name == "blocked":
                self.blocked.set()
                if not self.resume.wait(3):
                    raise RuntimeError("timed out")
            if name == "prefill-fail":
                raise RuntimeError("private engine detail")
            text = {"a": b"aa", "b": b"bbbbbb", "c": b"cc",
                    "decode-fail": b"xxxx", "reason": b"<think>x</think>ok"}.get(name, b"ok")
            sequence = ([257] * (512 if name == "slow" else 130)
                        if name in ("slow", "large") else list(text)) + [256]
            self.active[slot] = [sequence, 1, len(prompt), name]
            outputs.append(sequence[0])
        return outputs

    def decode(self, tokens, positions, slots):
        assert threading.current_thread() is self.owner
        self.calls.append(("decode", list(slots), list(positions)))
        results = []
        for token, position, slot in zip(tokens, positions, slots):
            seq, cursor, prompt_len, name = self.active[slot]
            assert token == seq[cursor - 1]
            assert position == prompt_len + cursor - 1
            if name == "decode-fail":
                raise RuntimeError("private engine detail")
            results.append(seq[cursor])
            self.active[slot][1] += 1
        return results

    def release(self, slot):
        assert threading.current_thread() is self.owner
        self.active.pop(slot, None)
        self.released.append(slot)
        self.released_event.set()


class Harness:
    def __init__(self, capacity=2, queue_size=8, start=True, trace=None):
        self.listener = Listener()
        self.jobs = queue.Queue(maxsize=queue_size)
        self.model = FakeBatch()
        self.codec = FakeCodec()
        self.capacity = capacity
        self.trace = trace
        self.thread = threading.Thread(target=self.run, daemon=True)
        if start:
            self.thread.start()

    def run(self):
        self.model.owner = threading.current_thread()
        batch_server._run(self.listener, self.jobs, self.model, self.codec,
                          "org/model", ["alias"], 4096, self.capacity, 0.003, self.trace)

    def start(self):
        self.thread.start()

    def close(self):
        self.model.resume.set()
        for _ in range(4):
            self.listener.incoming.put(None)
        self.jobs.put(None, timeout=3)
        self.thread.join(4)
        assert not self.thread.is_alive(), "model owner failed to stop"

    def send(self, data=None, method="infer.stream", half_close=False, rcvbuf=None, **params):
        if data is not None:
            params["prompt"] = json.dumps(data)
        client, peer = socket.socketpair()
        if rcvbuf is not None:
            client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
        client.settimeout(4)
        self.listener.incoming.put(peer)
        client.sendall(json.dumps({"id": "test", "method": method, "params": params}).encode() + b"\n")
        if half_close:
            client.shutdown(socket.SHUT_WR)
        return client

    def prequeue(self, data, request_id):
        client, peer = socket.socketpair()
        client.settimeout(4)
        reply = server.Reply(peer)
        reply.id = request_id
        self.jobs.put((reply, "infer.stream", {"prompt": json.dumps(data)}))
        return client


def receive(conn, status=200):
    with conn, conn.makefile("rb") as stream:
        events = [json.loads(line) for line in stream]
    assert events[-1]["event"] == "worker.done", events
    assert events[-1]["status"] == status, events
    return events


def data(text, **kwargs):
    return chat(text, **{"model": "alias", "max_tokens": 64, "temperature": 0, **kwargs})


class BatchServerTest(unittest.TestCase):
    def test_admission_passes_each_generation_budget_to_the_worker(self):
        h = Harness(capacity=2, start=False)
        self.addCleanup(h.close)
        seen = []

        def prefill_requests(prompts, slots, limits):
            seen.extend(zip(slots, limits))
            return h.model.prefill(prompts, slots)

        h.model.prefill_requests = prefill_requests
        clients = [h.prequeue(data("a", max_tokens=n), str(n)) for n in (1, 23)]
        h.start()
        for client in clients:
            receive(client)
        self.assertEqual(seen, [(0, 1), (1, 23)])

    def test_sixteen_sessions_enter_one_prefill(self):
        h = Harness(capacity=16, queue_size=32, start=False)
        self.addCleanup(h.close)
        clients = [h.prequeue(data("a", max_tokens=1), f"request-{i}") for i in range(16)]
        h.start()
        for client in clients:
            self.assertEqual(body(receive(client))["choices"][0]["message"]["content"], "a")
        self.assertEqual(h.model.calls[0][0], "prefill")
        self.assertEqual(len(h.model.calls[0][1]), 16)
        self.assertEqual(len(h.model.released), 16)

    def test_serve_configuration_and_opt_in_trace_file(self):
        for capacity in (0, 17, True):
            with self.assertRaisesRegex(ValueError, "capacity"):
                batch_server.serve(None, None, "m", [], 20, capacity)
        for delay in ("-1", "6", "nan"):
            with patch.dict(os.environ, {"OKTIN_BATCH_DELAY_MS": delay}):
                with self.assertRaisesRegex(ValueError, "DELAY"):
                    batch_server.serve(None, None, "m", [], 20, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            with patch.dict(os.environ, {"OKTIN_BATCH_DELAY_MS": "2", "OKTIN_BATCH_TRACE": str(path)}), \
                    patch.object(server, "_listener") as listener, \
                    patch.object(batch_server, "_run") as run:
                run.side_effect = lambda *args: batch_server._trace(args[-1], "decode", [1, 3], [4, 5])
                batch_server.serve(None, None, "m", [], 20, 2)
                listener.assert_called_once()
            record = json.loads(path.read_text())
            self.assertEqual(record["active"], 2)
            self.assertEqual(record["slots"], [1, 3])
            self.assertEqual(record["positions"], [4, 5])

    def test_batch_prefill_decode_positions_slot_reuse_and_trace(self):
        trace = io.StringIO()
        h = Harness(capacity=2, start=False, trace=trace)
        self.addCleanup(h.close)
        first = h.prequeue(data("a"), "first")
        second = h.prequeue(data("b", stream=True, stream_options={"include_usage": True}), "second")
        third = h.prequeue(data("c"), "third")
        h.start()
        self.assertEqual(body(receive(first))["choices"][0]["message"]["content"], "aa")
        stream = receive(second)
        self.assertEqual(stream[-2]["text"], "data: [DONE]\n\n")
        chunks = [json.loads(event["text"][6:]) for event in stream[:-2]]
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "")
                                 for c in chunks if c["choices"]), "bbbbbb")
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 7)
        self.assertEqual(body(receive(third))["choices"][0]["message"]["content"], "cc")
        prefill = [call for call in h.model.calls if call[0] == "prefill"]
        self.assertEqual(len(prefill[0][1]), 2, h.model.calls)
        self.assertEqual(len(prefill[1][1]), 1, h.model.calls)
        self.assertTrue(any(phase == "decode" and len(slots) == 2
                            for phase, slots, _ in h.model.calls))
        self.assertEqual(len(h.model.released), 3)
        records = [json.loads(line) for line in trace.getvalue().splitlines()]
        self.assertEqual(len(records), len(h.model.calls))
        for record, (phase, slots, vals) in zip(records, h.model.calls):
            self.assertEqual(record["phase"], phase)
            self.assertEqual(record["active"], len(slots))
            self.assertEqual(record["slots"], slots)
            self.assertEqual(record["lengths" if phase == "prefill" else "positions"], vals)
            self.assertEqual(set(record), {"time", "phase", "active", "slots",
                                           "lengths" if phase == "prefill" else "positions"})

    def test_invalid_requests_are_rejected_before_stream_and_model(self):
        h = Harness()
        self.addCleanup(h.close)
        for request in [data("a", temperature=1), data("a", max_tokens=4096),
                        data("a", n=2), data("a", stream_options="bad"), data("a", model="other")]:
            events = receive(h.send(request), 404 if request["model"] == "other" else 400)
            self.assertEqual(events[0]["event"], "delta")
            self.assertIn("error", body(events))
        self.assertEqual(h.model.calls, [])

    def test_ping_models_tokenize_and_half_closed_client(self):
        h = Harness()
        self.addCleanup(h.close)
        self.assertEqual(body(receive(h.send(method="ping")))["status"], "ok")
        self.assertEqual(len(body(receive(h.send(method="models.list")))["data"]), 2)
        self.assertEqual(body(receive(h.send({"prompt": "ab"}, method="tokenize")))["tokens"], [97, 98])
        self.assertEqual(body(receive(h.send({"tokens": [97, 98]}, method="detokenize")))["prompt"], "ab")
        self.assertEqual(body(receive(h.send(data("a"), half_close=True)))["choices"][0]["message"]["content"], "aa")

    def test_disconnect_releases_slot_and_does_not_stop_later_requests(self):
        h = Harness(capacity=1)
        self.addCleanup(h.close)
        first = h.send(data("blocked", stream=True))
        self.assertTrue(h.model.blocked.wait(2))
        first.close()
        h.model.resume.set()
        self.assertTrue(h.model.released_event.wait(2))
        self.assertEqual(body(receive(h.send(data("a"))))["choices"][0]["message"]["content"], "aa")
        self.assertEqual(h.model.active, {})

    def test_bounded_fifo_returns_busy_while_ping_remains_available(self):
        h = Harness(capacity=1, queue_size=1)
        self.addCleanup(h.close)
        first = h.send(data("blocked"))
        self.assertTrue(h.model.blocked.wait(2))
        second = h.send(data("a"))
        deadline = time.monotonic() + 2
        while h.jobs.qsize() != 1 and time.monotonic() < deadline:
            time.sleep(.005)
        self.assertEqual(h.jobs.qsize(), 1)
        self.assertIn("busy", body(receive(h.send(data("c")), 429))["error"]["message"])
        self.assertEqual(body(receive(h.send(method="ping")))["status"], "ok")
        h.model.resume.set()
        receive(first)
        receive(second)

    def test_slow_stream_consumer_cannot_block_other_requests(self):
        h = Harness(capacity=2)
        self.addCleanup(h.close)
        slow = h.send(data("slow", stream=True, max_tokens=512))
        self.addCleanup(slow.close)
        start = time.monotonic()
        result = receive(h.send(data("a")))
        self.assertLess(time.monotonic() - start, 2)
        self.assertEqual(body(result)["choices"][0]["message"]["content"], "aa")
        slow.close()
        deadline = time.monotonic() + 3
        while h.model.active and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual(h.model.active, {})

    def test_large_buffered_reply_drains_without_blocking_owner(self):
        # A normal reader must receive a response larger than the streaming
        # backlog allowance; the writer still sends it in bounded IPC frames.
        with patch.object(batch_server, "MAX_OUTBOX_BYTES", 512):
            h = Harness(capacity=1)
            self.addCleanup(h.close)
            result = body(receive(h.send(data("large", max_tokens=130))))
            self.assertEqual(len(result["choices"][0]["message"]["content"]), 130 * 8192)
            self.assertEqual(result["usage"]["completion_tokens"], 130)

    def test_slow_consumer_is_cancelled_when_output_backlog_fills(self):
        h = Harness(capacity=1)
        self.addCleanup(h.close)
        slow = h.send(data("slow", stream=True, max_tokens=512), rcvbuf=4096)
        self.addCleanup(slow.close)
        self.assertTrue(h.model.released_event.wait(3), "slow stream held its slot")
        decode_steps = sum(phase == "decode" for phase, _, _ in h.model.calls)
        self.assertLess(decode_steps, 511, "slow stream ran to its limit instead of being cancelled")
        self.assertEqual(h.model.active, {})
        self.assertEqual(body(receive(h.send(data("a"))))["choices"][0]["message"]["content"], "aa")

    def test_engine_failure_is_sanitized_and_releases_slots(self):
        h = Harness()
        self.addCleanup(h.close)
        failed = receive(h.send(data("prefill-fail")), 500)
        self.assertNotIn("private engine detail", str(failed))
        failed = receive(h.send(data("decode-fail", stream=True)))
        self.assertIn("error", failed[-3]["text"])
        self.assertNotIn("private engine detail", str(failed))
        self.assertEqual(body(receive(h.send(data("a"))))["choices"][0]["message"]["content"], "aa")
        self.assertEqual(h.model.active, {})

    def test_thinking_fragments_and_completion_limit(self):
        h = Harness()
        self.addCleanup(h.close)
        stream = receive(h.send(data("reason", stream=True)))
        chunks = [json.loads(event["text"][6:]) for event in stream[:-2]]
        self.assertEqual("".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks), "x")
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks), "ok")
        result = body(receive(h.send(data("a", max_tokens=1))))
        self.assertEqual(result["choices"][0]["message"]["content"], "a")
        self.assertEqual(result["choices"][0]["finish_reason"], "length")
        self.assertEqual(result["usage"]["completion_tokens"], 1)


if __name__ == "__main__":
    unittest.main()
