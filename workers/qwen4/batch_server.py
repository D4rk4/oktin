"""Opt-in greedy continuous batching for the private Qwen4 worker IPC.

Only the calling thread touches the codec and batch model. Socket readers and
bounded writers are separate, so a client cannot block the model owner.
"""
from collections import deque
import os
import queue
import select
import threading
import time
import uuid

if __package__:
    from . import server
else:
    import server


MAX_OUTBOX_BYTES = 1024 * 1024
MAX_OUTBOX_FRAMES = 256
WRITE_IDLE_SECONDS = 1.0


class Disconnected(Exception):
    """The peer disconnected or could not keep up with bounded output."""


class Outbox:
    """Serialize complete IPC frames to a bounded, independently drained queue."""

    def __init__(self, reply, permits):
        self.reply = reply
        self.conn = reply.conn
        self.conn.setblocking(False)
        self.permits = permits
        self.frames = queue.Queue(maxsize=MAX_OUTBOX_FRAMES)
        self.lock = threading.Lock()
        self.pending = 0
        self.dead = threading.Event()
        self.started = False
        self.thread = threading.Thread(target=self._send, daemon=True)
        self.thread.start()

    def cancel(self):
        self.dead.set()
        try:
            self.conn.shutdown(2)
        except OSError:
            pass
        try:
            self.conn.close()
        except OSError:
            pass
        try:
            self.frames.put_nowait(None)
        except queue.Full:
            pass

    def disconnected(self):
        if self.dead.is_set():
            return True
        try:
            # A zero-byte nonblocking send distinguishes a closed peer from a
            # peer that merely half-closed its request-writing direction.
            self.conn.send(b"")
            return False
        except BlockingIOError:
            return False
        except OSError:
            self.cancel()
            return True

    def _put(self, item, size, limit):
        with self.lock:
            if self.dead.is_set() or self.pending + size > limit:
                accepted = False
            else:
                try:
                    self.frames.put_nowait(item)
                except queue.Full:
                    accepted = False
                else:
                    self.pending += size
                    accepted = True
        if not accepted:
            self.cancel()
            raise Disconnected()

    def _enqueue(self, event, final=False, **fields):
        frame = (server._json(dict(id=self.reply.id, event=event, **fields)) + "\n").encode()
        self._put(("frame", frame, final, len(frame)), len(frame), MAX_OUTBOX_BYTES)

    def sse(self, obj):
        text = "data: " + server._json(obj) + "\n\n"
        if len(text.encode()) > server.CHUNK_LIMIT:
            raise ValueError("stream event too large")
        self._enqueue("worker.sse", text=text)
        self.started = True

    def finish(self, body=None, status=200, prompt=0, output=0):
        if self.started:
            if body is not None:
                self.sse(body)
            self._enqueue("worker.sse", text="data: [DONE]\n\n")
            status = 200
        else:
            text = server._json(body)
            size = len(text.encode())
            if size > server.FRAME_LIMIT:
                raise ValueError("response too large")
            # The writer chunks a complete buffered response lazily. Its size
            # is bounded by FRAME_LIMIT and the number of writers by permits.
            self._put(("body", text, (status, prompt, output), size), size, server.FRAME_LIMIT)
            return
        self._enqueue("worker.done", final=True, status=status, cached_tokens=0,
                      prompt_tokens=prompt, output_tokens=output)

    def error(self, status, message):
        kind = "invalid_request_error" if status < 500 else "server_error"
        self.finish({"error": {"message": message, "type": kind}}, status)

    def _send_frame(self, frame):
        view = memoryview(frame)
        deadline = time.monotonic() + WRITE_IDLE_SECONDS
        while view and not self.dead.is_set():
            wait = deadline - time.monotonic()
            if wait <= 0 or not select.select([], [self.conn], [], wait)[1]:
                raise TimeoutError("slow IPC reader")
            try:
                count = self.conn.send(view)
            except BlockingIOError:
                continue
            if not count:
                raise OSError("IPC peer closed")
            view = view[count:]
            deadline = time.monotonic() + WRITE_IDLE_SECONDS
        if view:
            raise OSError("IPC peer closed")

    def _send_body(self, text, status, prompt, output):
        for pos in range(0, len(text), server.CHUNK_LIMIT // 4):
            frame = server._json(dict(id=self.reply.id, event="delta",
                                      text=text[pos:pos + server.CHUNK_LIMIT // 4]))
            self._send_frame((frame + "\n").encode())
        frame = server._json(dict(id=self.reply.id, event="worker.done", status=status,
                                  cached_tokens=0, prompt_tokens=prompt, output_tokens=output))
        self._send_frame((frame + "\n").encode())

    def _send(self):
        try:
            while not self.dead.is_set():
                item = self.frames.get()
                if item is None:
                    break
                kind, data, final, size = item
                if kind == "body":
                    self._send_body(data, *final)
                    final = True
                else:
                    self._send_frame(data)
                with self.lock:
                    self.pending -= size
                if final:
                    break
        except (OSError, ValueError):
            pass
        finally:
            self.cancel()
            self.permits.release()


def _read(reply, models, jobs):
    method, params = server._request(reply)
    if method == "ping":
        return reply.finish({"status": "ok"})
    if method == "models.list":
        name = params.get("model")
        if name is None:
            return reply.finish({"object": "list", "data": list(models.values())})
        if isinstance(name, str) and name in models:
            return reply.finish(models[name])
        return reply.error(404, "unknown model")
    if method not in ("infer.stream", "tokenize", "detokenize"):
        return reply.error(404, "unsupported worker method")
    reply.conn.setblocking(False)
    try:
        jobs.put_nowait((reply, method, params))
    except queue.Full:
        reply.conn.settimeout(1)
        raise
    return True


def _reader(listener, models, jobs):
    while True:
        try:
            conn, _ = listener.accept()
        except OSError:
            return
        conn.settimeout(5)
        server._handle(server.Reply(conn), _read, models, jobs)


class Task:
    def __init__(self, outbox, prompt, data, model, limit, codec, slot):
        self.outbox = outbox
        self.prompt = prompt
        self.model = model
        self.limit = limit
        self.codec = codec
        self.slot = slot
        self.stream = bool(server._flag(data, "stream"))
        self.include_usage = bool(server._flag(server._object(data.get("stream_options", {})), "include_usage"))
        self.thinking = codec.thinking(prompt)
        self.fragments = server.FragmentStream(codec, self.thinking)
        self.meta = dict(id="chatcmpl-" + uuid.uuid4().hex, model=model, created=int(time.time()))
        self.ids = []
        self.count = 0
        self.last = None

    def chunk(self, delta, reason=None):
        choice = dict(index=0, delta=delta, finish_reason=reason)
        self.outbox.sse(dict(self.meta, object="chat.completion.chunk", choices=[choice]))

    def start(self):
        if self.stream:
            self.chunk({"role": "assistant"})

    def add(self, token):
        if type(token) is not int or token < 0:
            raise ValueError("invalid model token")
        self.count += 1
        stopped = token in self.codec.eos
        if not stopped:
            self.ids.append(token)
            self.last = token
            if self.stream:
                for field, text in self.fragments.push(token):
                    self.chunk({field: text})
        if stopped or self.count >= self.limit:
            self.finish(stopped)
            return True
        return False

    def finish(self, stopped):
        if self.stream:
            for field, text in self.fragments.finish():
                self.chunk({field: text})
        msg = server._message(self.codec, self.ids, self.thinking)
        calls = msg.get("tool_calls")
        reason = "tool_calls" if calls else "stop" if stopped else "length"
        reasoning = msg.get("reasoning_content")
        usage = dict(prompt_tokens=len(self.prompt), completion_tokens=self.count,
                     total_tokens=len(self.prompt) + self.count,
                     prompt_tokens_details={"cached_tokens": 0},
                     completion_tokens_details={"reasoning_tokens": len(self.codec.encode(reasoning)) if reasoning else 0})
        result = None
        if self.stream:
            if calls:
                self.chunk({"tool_calls": [dict(call, index=i) for i, call in enumerate(calls)]})
            self.chunk({}, reason)
            if self.include_usage:
                self.outbox.sse(dict(self.meta, object="chat.completion.chunk", choices=[], usage=usage))
        else:
            result = dict(self.meta, object="chat.completion",
                          choices=[dict(index=0, message=msg, finish_reason=reason)], usage=usage)
        self.outbox.finish(result, prompt=len(self.prompt), output=self.count)


def _prepare(outbox, method, params, codec, models, max_context, slot):
    data = server._body(method, params)
    model = data.get("model", params.get("model", next(iter(models))))
    if not isinstance(model, str) or model not in models:
        outbox.error(404, "unknown model")
        return None
    if method == "detokenize":
        outbox.finish(server._detokenize(codec, data, max_context))
        return None
    if method == "tokenize" and isinstance(data.get("prompt"), str):
        prompt = codec.encode(data["prompt"])
    else:
        prompt = server._prompt(codec, data)
    if len(prompt) > max_context:
        raise ValueError("context length exceeded")
    if method == "tokenize":
        outbox.finish(dict(tokens=prompt, count=len(prompt), max_model_len=max_context))
        return None
    if not prompt:
        raise ValueError("empty inference prompt")
    limit, temperature, _, _, _ = server._sampling(data, max_context - len(prompt))
    if temperature != 0:
        raise ValueError("batched worker only supports greedy temperature=0")
    return Task(outbox, prompt, data, model, limit, codec, slot)


def _report_error(outbox, status, message):
    try:
        outbox.error(status, message)
    except (Disconnected, OSError, ValueError):
        outbox.cancel()


def _trace(trace, phase, slots, values):
    if trace is not None:
        key = "lengths" if phase == "prefill" else "positions"
        trace.write(server._json(dict(time=time.time(), phase=phase, active=len(slots),
                                     slots=slots, **{key: values})) + "\n")
        trace.flush()


def _finish(model, active, task):
    # This thread cannot admit another task until release returns. Removing the
    # task first also prevents a failed release from being retried during exit.
    del active[task.slot]
    model.release(task.slot)


def _check_output(tokens, count):
    if not isinstance(tokens, (list, tuple)) or len(tokens) != count:
        raise ValueError("invalid batched model result")
    return tokens


def _step(model, active, tasks, prefill, trace):
    slots = [task.slot for task in tasks]
    values = [len(task.prompt) if prefill else len(task.prompt) + len(task.ids) - 1 for task in tasks]
    try:
        if prefill:
            prompts = [task.prompt for task in tasks]
            if hasattr(model, "prefill_requests"):
                tokens = model.prefill_requests(prompts, slots, [task.limit for task in tasks])
            else:
                tokens = model.prefill(prompts, slots)
        else:
            tokens = model.decode([task.last for task in tasks], values, slots)
        tokens = _check_output(tokens, len(tasks))
    except Exception:
        for task in tasks:
            _report_error(task.outbox, 500, "generation failed")
            _finish(model, active, task)
        return
    _trace(trace, "prefill" if prefill else "decode", slots, values)
    for task, token in zip(tasks, tokens):
        try:
            if prefill:
                task.start()
            finished = task.add(token)
        except Disconnected:
            finished = True
        except Exception:
            _report_error(task.outbox, 500, "generation failed")
            finished = True
        if finished:
            _finish(model, active, task)


def _admit(job, permits, codec, models, max_context, slot):
    reply, method, params = job
    try:
        outbox = Outbox(reply, permits)
    except Exception:
        permits.release()
        reply.conn.close()
        return None
    if outbox.disconnected():
        outbox.cancel()
        return None
    try:
        return _prepare(outbox, method, params, codec, models, max_context, slot)
    except Disconnected:
        return None
    except (ValueError, RecursionError, OverflowError) as error:
        _report_error(outbox, 400, str(error)[:256])
    except Exception:
        _report_error(outbox, 500, "generation failed")
    return None


def _run(listener, jobs, model, codec, name, aliases, max_context, capacity, delay, trace=None):
    models = {n: dict(id=n, root=name, object="model", created=0, owned_by="oktin", max_model_len=max_context)
              for n in [name, *aliases]}
    for _ in range(4):
        threading.Thread(target=_reader, args=(listener, models, jobs), daemon=True).start()
    active = {}
    pending = deque()
    permits = threading.BoundedSemaphore(capacity * 2)
    stopping = False
    try:
        while True:
            free = [slot for slot in range(capacity) if slot not in active]
            if free and not pending and not stopping:
                try:
                    item = jobs.get() if not active else jobs.get_nowait()
                except queue.Empty:
                    item = ...
                if item is None:
                    stopping = True
                elif item is not ...:
                    pending.append(item)
            if free and pending and not stopping:
                deadline = time.monotonic() + delay
                while len(pending) < len(free):
                    wait = deadline - time.monotonic()
                    if wait <= 0:
                        break
                    try:
                        item = jobs.get(timeout=wait)
                    except queue.Empty:
                        break
                    if item is None:
                        stopping = True
                        break
                    pending.append(item)
            new = []
            while free and pending and permits.acquire(blocking=False):
                slot = free[0]
                task = _admit(pending.popleft(), permits, codec, models, max_context, slot)
                if task is not None:
                    free.pop(0)
                    active[slot] = task
                    new.append(task)
            if new:
                _step(model, active, new, True, trace)
            for task in list(active.values()):
                if task.outbox.disconnected():
                    task.outbox.cancel()
                    _finish(model, active, task)
            if active:
                _step(model, active, list(active.values()), False, trace)
            elif stopping and not pending:
                break
            elif pending:
                time.sleep(0.005)
    finally:
        for task in list(active.values()):
            task.outbox.cancel()
            try:
                _finish(model, active, task)
            except Exception:
                pass
        while pending:
            pending.popleft()[0].conn.close()
        while True:
            try:
                item = jobs.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                item[0].conn.close()


def serve(model, codec, name, aliases, max_context, capacity):
    """Serve on the calling thread after the batch model has been warmed up."""
    if type(capacity) is not int or not 1 <= capacity <= 16:
        raise ValueError("batch capacity must be between 1 and 16")
    delay_ms = float(os.getenv("OKTIN_BATCH_DELAY_MS", "3"))
    if not 0 <= delay_ms <= 5:
        raise ValueError("OKTIN_BATCH_DELAY_MS must be between 0 and 5")
    jobs = queue.Queue(maxsize=capacity * 2)
    trace_path = os.environ.get("OKTIN_BATCH_TRACE")
    trace = open(trace_path, "a", encoding="utf-8") if trace_path else None
    try:
        with server._listener() as listener:
            _run(listener, jobs, model, codec, name, aliases, max_context, capacity, delay_ms / 1000, trace)
    finally:
        if trace is not None:
            trace.close()
