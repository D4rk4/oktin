"""Private, one-request-per-connection Oktin IPC for the Qwen4 text worker."""

from itertools import islice
from contextlib import contextmanager
import json
import os
from pathlib import Path
import queue
import socket
import stat
import threading
import time
import uuid


FRAME_LIMIT = 32 * 1024 * 1024
CHUNK_LIMIT = 1024 * 1024
MARKERS = ("<think>", "</think>", "<tool_call>")


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class Reply:
    def __init__(self, conn):
        self.conn = conn
        self.id = ""
        self.started = False

    def send(self, event, **fields):
        line = _json(dict(id=self.id, event=event, **fields))
        self.conn.sendall(line.encode() + b"\n")

    def sse(self, obj):
        text = "data: " + _json(obj) + "\n\n"
        if len(text.encode()) > CHUNK_LIMIT:
            raise ValueError("stream event too large")
        self.send("worker.sse", text=text)
        self.started = True

    def finish(self, body=None, status=200, prompt=0, output=0, cached=0):
        if self.started:
            if body is not None:
                self.sse(body)
            self.send("worker.sse", text="data: [DONE]\n\n")
            status = 200  # HTTP headers have already been sent by oktin-edge.
        else:
            text = _json(body)
            if len(text.encode()) > FRAME_LIMIT:
                raise ValueError("response too large")
            # Leave space for four-byte code points and JSON escaping.
            for pos in range(0, len(text), CHUNK_LIMIT // 4):
                self.send("delta", text=text[pos:pos + CHUNK_LIMIT // 4])
        self.send("worker.done", status=status, cached_tokens=cached,
                  prompt_tokens=prompt, output_tokens=output)

    def error(self, status, message):
        kind = "invalid_request_error" if status < 500 else "server_error"
        self.finish({"error": {"message": message, "type": kind}}, status)


def _integer(value, name, lo, hi):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    return value


def _flag(obj, name, default=False):
    value = obj.get(name, default)
    if value is not None and type(value) is not bool:
        raise ValueError(f"invalid {name}")
    return value


def _object(value):
    if not isinstance(value, dict):
        raise ValueError("expected JSON object")
    return value


def _array(value, name, limit):
    if not isinstance(value, list) or len(value) > limit:
        raise ValueError(f"invalid {name}")
    return value


def _text_message(msg):
    role = _object(msg).get("role")
    if role not in ("system", "developer", "user", "assistant", "tool"):
        raise ValueError("invalid message role")
    content = msg.get("content")
    if isinstance(content, str):
        return
    if content is None and role == "assistant" and msg.get("tool_calls"):
        return
    pieces = []
    for part in _array(content, "message content", 4096):
        if _object(part).get("type") != "text" or not isinstance(part.get("text"), str):
            raise ValueError("only text content is supported")
        pieces.append(part["text"])
    msg["content"] = "".join(pieces)


def _tools(data):
    tools = data.get("tools")
    if tools is not None:
        for tool in _array(tools, "tools", 256):
            function = _object(tool).get("function")
            name = _object(function).get("name")
            if tool.get("type") != "function" or not isinstance(name, str) or not name:
                raise ValueError("expected a function tool")
    choice = data.get("tool_choice", "auto")
    if choice not in (None, "auto", "none"):
        raise ValueError("only auto or none tool_choice is supported")
    return None if choice == "none" else tools


def _prompt(tokenizer, data):
    messages = _array(data.get("messages"), "messages", 4096)
    if not messages:
        raise ValueError("messages cannot be empty")
    for msg in messages:
        _text_message(msg)
    template = _object(data.get("chat_template_kwargs", {}))
    kwargs = {**data, **template}
    effort = kwargs.get("reasoning_effort")
    if effort is not None and not isinstance(effort, str):
        raise ValueError("invalid reasoning_effort")
    return tokenizer.chat(messages, _tools(data),
                          _flag(kwargs, "enable_thinking", None), effort,
                          _flag(kwargs, "preserve_thinking", True))


def _sampling(data, remaining):
    _integer(data.get("n", 1), "n", 1, 1)
    for option in ("audio", "modalities", "logprobs", "top_logprobs", "stop", "response_format", "logit_bias",
                   "frequency_penalty", "presence_penalty", "repetition_penalty"):
        if data.get(option):
            raise ValueError(f"unsupported option: {option}")
    limit = data.get("max_completion_tokens", data.get("max_tokens", min(remaining, 1024)))
    _integer(limit, "max_tokens", 1, remaining)
    temperature = data.get("temperature", 1.0)
    top_p = data.get("top_p", .95)
    if type(temperature) not in (float, int) or not 0 <= temperature <= 2:
        raise ValueError("invalid temperature")
    if type(top_p) not in (float, int) or not 0 < top_p <= 1:
        raise ValueError("invalid top_p")
    top_k = _integer(data.get("top_k", 20), "top_k", -1, 2**31 - 1)
    seed = data.get("seed")
    if seed is not None:
        _integer(seed, "seed", -(2**63), 2**63 - 1)
    return limit, temperature, top_p, top_k, seed


class FragmentStream:
    """Incremental Unicode and marker parsing shared by serial and batched streams."""

    def __init__(self, tokenizer, thinking):
        self.tokenizer = tokenizer
        self.field = "reasoning_content" if thinking else "content"
        self.pending = []
        self.tail = ""
        self.finished = False

    def push(self, token):
        if self.finished:
            return []
        # A token may end partway through a UTF-8 code point.
        self.pending.append(token)
        piece = self.tokenizer.decode(self.pending)
        if piece.endswith("\ufffd") and len(self.pending) < 8:
            return []
        self.pending.clear()
        self.tail += piece
        chunks = []
        while self.tail:
            if self.tail.startswith("<tool_call>"):
                self.finished = True
                break
            if self.tail.startswith("<think>"):
                self.field, self.tail = "reasoning_content", self.tail[7:]
            elif self.tail.startswith("</think>"):
                self.field, self.tail = "content", self.tail[8:]
            elif any(tag.startswith(self.tail) for tag in MARKERS):
                break
            else:
                rest, marker, next_text = self.tail[1:].partition("<")
                chunks.append((self.field, self.tail[0] + rest))
                self.tail = marker + next_text
        return chunks

    def finish(self):
        if not self.finished and self.tail == "<":
            self.tail = ""
            return [(self.field, "<")]
        return []


def _fragments(ids, tokenizer, thinking):
    """Emit complete Unicode spans. Leave tool arguments for the template parser."""
    fragments = FragmentStream(tokenizer, thinking)
    for token in ids:
        yield from fragments.push(token)
        if fragments.finished:
            return
    yield from fragments.finish()


def _message(tokenizer, ids, thinking):
    try:
        result = tokenizer.parse(ids, thinking)
    except ValueError:
        # Truncation can leave a tag or function arguments unfinished.
        spans = {"content": [], "reasoning_content": []}
        for key, text in _fragments(ids, tokenizer, thinking):
            spans[key].append(text)
        result = {k: "".join(v) for k, v in spans.items() if v}
    result.setdefault("content", "")
    result["role"] = "assistant"
    if result.get("tool_calls"):
        result["tool_calls"] = [
            {"id": "call_" + uuid.uuid4().hex, "type": "function",
             "function": {"name": call["name"], "arguments": _json(call["arguments"])}}
            for call in result["tool_calls"]
        ]
    return result


def _generate(engine, tokenizer, prompt, params, chunk):
    thinking = tokenizer.thinking(prompt)
    output = []
    stopped = False

    def generate():
        nonlocal stopped
        for token in islice(engine.generate(prompt, *params), params[0]):
            if token in tokenizer.eos:
                stopped = True
                break
            output.append(token)
            yield token

    tokens = generate()
    if chunk:
        chunk({"role": "assistant"})
        for key, text in _fragments(tokens, tokenizer, thinking):
            chunk({key: text})
    # Finish any structured tool arguments withheld from the text stream.
    for _ in tokens:
        pass
    return _message(tokenizer, output, thinking), len(output) + int(stopped), stopped


def _chat(reply, engine, tokenizer, model, data, prompt, remaining):
    params = _sampling(data, remaining)
    stream = _flag(data, "stream")
    include_usage = _flag(_object(data.get("stream_options", {})), "include_usage")
    meta = dict(id="chatcmpl-" + uuid.uuid4().hex, model=model, created=int(time.time()))

    def chunk(delta, reason=None):
        choice = dict(index=0, delta=delta, finish_reason=reason)
        reply.sse(dict(meta, object="chat.completion.chunk", choices=[choice]))

    msg, count, stopped = _generate(engine, tokenizer, prompt, params, chunk if stream else None)
    # Publish only a successfully evaluated prompt. Streaming clients have
    # already seen content; completion acknowledges the finished disk write.
    if getattr(engine, "cache", None) is not None:
        engine.cache.flush(engine.model)
    cached = getattr(engine, "cached_tokens", 0)
    calls = msg.get("tool_calls")
    reason = "tool_calls" if calls else "stop" if stopped else "length"

    def usage():
        reasoning = msg.get("reasoning_content")
        details = {"reasoning_tokens": len(tokenizer.encode(reasoning)) if reasoning else 0}
        drafted = getattr(engine, "draft_tokens", 0)
        if drafted > 0:
            accepted = getattr(engine, "accepted_tokens", 0)
            details.update(accepted_prediction_tokens=accepted,
                           rejected_prediction_tokens=drafted - accepted)
        return dict(prompt_tokens=len(prompt), completion_tokens=count,
                    total_tokens=len(prompt) + count,
                    prompt_tokens_details={"cached_tokens": cached},
                    completion_tokens_details=details)

    result = None
    if stream:
        if calls:
            chunk({"tool_calls": [dict(c, index=i) for i, c in enumerate(calls)]})
        chunk({}, reason)
        if include_usage:
            reply.sse(dict(meta, object="chat.completion.chunk", choices=[], usage=usage()))
    else:
        choice = dict(index=0, message=msg, finish_reason=reason)
        result = dict(meta, object="chat.completion", choices=[choice], usage=usage())
    reply.finish(result, prompt=len(prompt), output=count, cached=cached)


def _detokenize(tokenizer, data, max_context):
    ids = _array(data.get("tokens"), "tokens", max_context)
    for token in ids:
        _integer(token, "token id", 0, 2**31 - 1)
    try:
        return {"prompt": tokenizer.decode(ids)}
    except (KeyError, IndexError) as exc:
        raise ValueError("unknown token id") from exc


def _body(method, params):
    raw = params.get("prompt")
    limit = 16 if method == "infer.stream" else 2
    if not isinstance(raw, str) or len(raw.encode()) > limit * CHUNK_LIMIT:
        raise ValueError("invalid prompt")
    return _object(json.loads(raw))


def _execute(reply, method, params, engine, tokenizer, models, max_context):
    data = _body(method, params)
    model = data.get("model", params.get("model", next(iter(models))))
    if not isinstance(model, str) or model not in models:
        return reply.error(404, "unknown model")
    if method == "detokenize":
        return reply.finish(_detokenize(tokenizer, data, max_context))
    if method == "tokenize" and isinstance(data.get("prompt"), str):
        prompt = tokenizer.encode(data["prompt"])
    else:
        prompt = _prompt(tokenizer, data)
    if len(prompt) > max_context:
        raise ValueError("context length exceeded")
    if method == "tokenize":
        return reply.finish(dict(tokens=prompt, count=len(prompt), max_model_len=max_context))
    # Edge supplies the authenticated tenant outside the client-controlled JSON.
    tenant = params.get("system")
    engine.tenant = tenant if isinstance(tenant, str) and tenant else None
    _chat(reply, engine, tokenizer, model, data, prompt, max_context - len(prompt))


def _request(reply):
    with reply.conn.makefile("rb") as stream:
        line = stream.readline(FRAME_LIMIT)
    if not line.endswith(b"\n"):
        raise ValueError("invalid IPC frame")
    req = _object(json.loads(line.decode()))
    request_id = req.get("id")
    if not isinstance(request_id, str) or len(request_id.encode()) > 128:
        raise ValueError("invalid id")
    reply.id = request_id
    return req.get("method"), _object(req.get("params", {}))


def _read(reply, models, jobs):
    method, params = _request(reply)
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
    jobs.put_nowait((reply, method, params))
    return True


def _handle(reply, action, *args):
    """The reader transfers its socket to the model loop only on successful enqueue."""
    transferred = False
    try:
        try:
            transferred = action(reply, *args)
        except queue.Full:
            reply.error(429, "worker busy")
        except (ValueError, RecursionError, OverflowError) as error:
            reply.error(400, str(error)[:256])
        except OSError:
            return
        except Exception:
            reply.error(500, "generation failed")
    except OSError:
        pass  # The HTTP client left.
    finally:
        if not transferred:
            reply.conn.close()


def _reader(listener, models, jobs):
    while True:
        try:
            conn, _ = listener.accept()
        except OSError:
            return
        conn.settimeout(30)
        _handle(Reply(conn), _read, models, jobs)


def _run(listener, jobs, engine, tokenizer, model, aliases, max_context):
    models = {name: dict(id=name, root=model, object="model", created=0, owned_by="oktin", max_model_len=max_context)
              for name in [model, *aliases]}
    for _ in range(4):
        threading.Thread(target=_reader, args=(listener, models, jobs), daemon=True).start()
    while job := jobs.get():
        reply, method, params = job
        _handle(reply, _execute, method, params, engine, tokenizer, models, max_context)


@contextmanager
def _listener():
    """Bind the private worker socket and remove it when the owner exits."""
    path = Path(os.environ["OKTIN_WORKER_SOCKET"])
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = path.parent.lstat()
    if not stat.S_ISDIR(directory.st_mode) or directory.st_uid != os.geteuid() or directory.st_mode & 0o077:
        raise PermissionError("OKTIN_WORKER_SOCKET requires a private directory")
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(path))
        try:
            path.chmod(0o600)
            listener.listen(16)
            yield listener
        finally:
            path.unlink(missing_ok=True)


def serve(engine, tokenizer, model, aliases, max_context):
    """Run all tokenizer and model operations on this thread, including CUDA launches."""
    jobs = queue.Queue(maxsize=8)
    with _listener() as listener:
        _run(listener, jobs, engine, tokenizer, model, aliases, max_context)
