"""Use the checkpoint BPE data and a pinned Qwen4 chat encoder, entirely offline."""
import hashlib
import json
import sys
import types

import tiktoken
from tiktoken.load import load_tiktoken_bpe


def chat_protocol(path, expected):
    # Only an explicitly trusted encoder may execute. Check the actual bytes
    # consumed below, never a hash supplied by the model directory.
    source = path.read_bytes()
    if not expected or hashlib.sha256(source).hexdigest() != expected:
        raise ValueError("unapproved Qwen4 chat encoder digest")
    module = types.ModuleType("oktin_qwen4_protocol")
    sys.modules[module.__name__] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


class Codec:
    def __init__(self, path, digest, vocab_size):
        self.protocol = chat_protocol(path / "encoding_qwen4.py", digest)
        config = json.loads((path / "tokenizer_config.json").read_text())
        ranks = load_tiktoken_bpe(str(path / "tiktoken.model"))
        special = config["added_tokens_decoder"]
        names = {special.get(str(i), {}).get("content", f"<|reserved_token_{i}|>"): i
                 for i in range(len(ranks), vocab_size)}
        self.bpe = tiktoken.Encoding("qwen4", pat_str=config["pretokenize_regex"],
                                     mergeable_ranks=ranks, special_tokens=names,
                                     explicit_n_vocab=vocab_size)
        self.think = names["<think>"]
        self.eos = {names["<|im_end|>"], names["<|endoftext|>"]}

    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            return self.bpe.encode(text, allowed_special="all")
        return self.bpe.encode_ordinary(text)

    def encode(self, text):
        return self.tokenize_segment(text, allow_special=True)

    def decode(self, ids, **kwargs):
        return self.bpe.decode([ids] if isinstance(ids, int) else ids)

    def chat(self, messages, tools=None, enable_thinking=None, reasoning_effort=None,
             preserve_thinking=True):
        segments = self.protocol.Qwen4ChatEncoder(self).encode(
            messages, tools=tools, add_generation_prompt=True,
            enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking)
        ids = []
        for segment in segments:
            ids.extend(self.tokenize_segment(segment.text, allow_special=segment.allow_special))
        return ids

    def thinking(self, prompt):
        return bool(prompt and prompt[-1] == self.think)

    def parse(self, ids, thinking):
        prefix = [self.think] if thinking else []
        return self.protocol.parse_assistant_response_ids(prefix + ids, self)
